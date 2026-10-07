
from __future__ import annotations

import argparse
import os
import sys
from typing import Sequence

sys.path.append(os.getcwd())

import numpy as np
import pandas as pd
import torch
from tqdm import tqdm

import pufferlib
import yaml
from box import Box

from gpudrive.env.constants import MAX_REL_AGENT_POS
from gpudrive.env.config import EnvConfig, RenderConfig
from gpudrive.env.dataset import SceneDataLoader
from gpudrive.env.env_torch import GPUDriveTorchEnv
from gpudrive.networks.late_fusion import NeuralNet, sample_logits
from gpudrive.integrations.rl.figure.intervention_metrics import (
    attach_rollout_metrics,
    build_continuous_target_traj,
    build_counterfactual_target_traj,
    category_summary,
    half_diagonal,
    load_and_normalize,
)

FUTURE_STEPS = [10, 20, 30, 40]
ALPHA_DEFAULT = 0.5


def traj_ade(a: np.ndarray, b: np.ndarray) -> float:
    """Average displacement error between two (H, 2) trajectories."""
    H = min(len(a), len(b))
    if H == 0:
        return float("nan")
    d = np.linalg.norm(np.asarray(a[:H], dtype=float) - np.asarray(b[:H], dtype=float), axis=-1)
    return float(np.nanmean(d))


def load_config(config_path: str = "baselines/ppo/config/ppo_base_puffer.yaml"):
    with open(config_path, "r") as f:
        config = Box(yaml.safe_load(f))
    return pufferlib.namespace(**config)


def load_rl_policy(model_path: str, config_path: str = "baselines/ppo/config/ppo_base_puffer.yaml"):
    """Load PPO NeuralNet from a ``*.pt`` checkpoint (``parameters`` state dict)."""
    config = load_config(config_path)
    params = torch.load(model_path, weights_only=False)
    sd = params["parameters"] if isinstance(params, dict) and "parameters" in params else params
    input_dim = int(sd["ego_embed.0.weight"].shape[0])
    hidden_dim = int(sd["shared_embed.0.weight"].shape[0])
    policy = NeuralNet(
        input_dim=input_dim,
        action_dim=91,
        hidden_dim=hidden_dim,
        config=config.environment,
    ).to("cuda")
    policy.load_state_dict(sd)
    policy.eval()
    return policy


def _partner_tokens(policy, obs):
    """Return partner_embed tokens (B, 127, D) before max-pool / LP embed edit."""
    _ego, road_objects, _rg = policy.unpack_obs(obs)
    return policy.partner_embed(road_objects).clone()


def restrict_delta_to_winning_dims(
    partner_tok: torch.Tensor,
    delta: torch.Tensor,
    partner_invalid: torch.Tensor | None,
    margin: float = 1e-4,
) -> torch.Tensor:

    _bsz, n_slots, _dim = partner_tok.shape
    pooled = partner_tok
    if partner_invalid is not None:
        invalid = partner_invalid.to(device=partner_tok.device, dtype=torch.bool)
        if invalid.shape[:2] != partner_tok.shape[:2]:
            raise ValueError(
                f"partner_invalid {tuple(invalid.shape)} != tokens {tuple(partner_tok.shape[:2])}"
            )
        invalid = invalid & ~invalid.all(dim=-1, keepdim=True)
        pooled = partner_tok.masked_fill(invalid.unsqueeze(-1), -1.0e4)
    top_vals, top_idx = pooled.topk(2, dim=1)
    slot_ids = torch.arange(n_slots, device=partner_tok.device).view(1, n_slots, 1)
    win = top_idx[:, 0, :].unsqueeze(1) == slot_ids
    edited = delta.abs().sum(-1) > 0
    keep = win & edited.unsqueeze(-1)
    winner_is_top = top_idx[:, 0, :].unsqueeze(1) == slot_ids
    runner = torch.where(
        winner_is_top,
        top_vals[:, 1, :].unsqueeze(1),
        top_vals[:, 0, :].unsqueeze(1),
    )
    floor = runner + float(margin) - partner_tok
    clipped = torch.maximum(delta, floor)
    return torch.where(keep, clipped, torch.zeros_like(delta))


def get_context_with_partner_delta(
    policy, obs, masks=None, partner_delta=None, partner_invalid=None
):
    """Encode obs with optional partner-token delta (RL late-fusion).

    Edit ``partner_embed`` tokens, drop nonexistent slots, max-pool, then
    ``shared_embed``. Empty slots (partner mask == 2) otherwise win most of
    the max and the actor never reads the edited vehicle.
    """
    ego_state, road_objects, road_graph = policy.unpack_obs(obs)
    ego_embed = policy.ego_embed(ego_state)
    partner_tok = policy.partner_embed(road_objects)
    if partner_delta is not None:
        partner_tok = partner_tok + partner_delta
    if partner_invalid is not None:
        invalid = partner_invalid.to(device=partner_tok.device, dtype=torch.bool)
        if invalid.shape[:2] != partner_tok.shape[:2]:
            raise ValueError(
                f"partner_invalid {tuple(invalid.shape)} != tokens {tuple(partner_tok.shape[:2])}"
            )
        # A row of all-empty slots keeps the unmasked tokens.
        invalid = invalid & ~invalid.all(dim=-1, keepdim=True)
        partner_tok = partner_tok.masked_fill(invalid.unsqueeze(-1), -1.0e4)
    partner_embed, _ = partner_tok.max(dim=1)
    road_map_embed, _ = policy.road_map_embed(road_graph).max(dim=1)
    embed = torch.cat([ego_embed, partner_embed, road_map_embed], dim=1)
    return policy.shared_embed(embed)


def build_probe_delta(
    other_lp_models,
    intervention_idx: int,
    labels_4: np.ndarray,
    other_indices,
    other_labels_12,
    mode: str = "mean",
    control: str = "semantic",
    embed_dim: int = 64,
    device: str = "cuda",
    seed: int = 0,
    alpha: float = ALPHA_DEFAULT,
    sign: float = 1.0,
) -> torch.Tensor:

    labels_sem = np.asarray(labels_4, dtype=np.int64).reshape(4)
    other_labels_sem = np.asarray(other_labels_12, dtype=np.int64).reshape(-1)
    sgn = float(sign)

    w0 = other_lp_models[0].head.weight  # (64, D)
    D = w0.shape[1]
    weights = torch.zeros(127, D, 4, device=device)
    for i, lp in enumerate(other_lp_models):
        w = lp.head.weight
        weights[intervention_idx, :, i] = w[int(labels_sem[i])] * alpha * sgn
        if mode != "one" and other_indices is not None:
            for j, oi in enumerate(other_indices):
                if oi is None or int(oi) < 0:
                    continue
                weights[int(oi), :, i] = w[int(other_labels_sem[j * 4 + i])] * alpha * sgn
    if mode == "mean":
        sem = weights.mean(-1)
    elif mode == "sum":
        sem = weights.sum(-1)
    else:
        sem = weights[..., 0]

    if control == "semantic":
        combined = sem
    elif control == "random":
        rng = np.random.default_rng(int(seed))
        rnd_np = rng.standard_normal(size=tuple(sem.shape)).astype(np.float32)
        rnd = torch.from_numpy(rnd_np).to(device=device, dtype=sem.dtype)
        sem_norm = sem.norm(dim=-1, keepdim=True).clamp(min=1e-6)
        rnd = rnd / rnd.norm(dim=-1, keepdim=True).clamp(min=1e-6) * sem_norm
        mask = (sem.abs().sum(-1, keepdim=True) > 0).float()
        combined = rnd * mask
    else:
        raise ValueError(f"Unknown control={control}")

    return combined.unsqueeze(0)  # (1, 127, D)


@torch.no_grad()
def read_base_lp_preds(
    other_lp_models,
    partner_tokens: torch.Tensor,
    intervention_idx: int,
) -> list[int]:
    """Argmax other-LP predictions on one partner token (pre-edit)."""
    tok = partner_tokens[0] if partner_tokens.dim() == 3 else partner_tokens
    idx = int(intervention_idx)
    x = tok[idx].unsqueeze(0)
    preds = []
    for lp in other_lp_models:
        preds.append(int(lp(x).squeeze(0).argmax().item()))
    return preds


def transfer_label_delta(
    labels_star_pri: Sequence[int],
    labels_base_pri: Sequence[int],
    labels_base_near: Sequence[int],
) -> list[int]:

    out = []
    for s, b, n in zip(labels_star_pri, labels_base_pri, labels_base_near):
        out.append(int((int(n) + (int(s) - int(b))) % 64))
    return out


def select_pool_survivors(
    partner_tokens: torch.Tensor,
    partner_mask: np.ndarray,
    dist_m: np.ndarray,
    max_dist_m: float,
    min_wins: int,
    max_k: int,
) -> list[int]:

    tok = partner_tokens[0] if partner_tokens.dim() == 3 else partner_tokens
    mask = np.asarray(partner_mask).reshape(-1)
    dist = np.asarray(dist_m, dtype=float).reshape(-1)
    n = int(min(tok.shape[0], len(mask), len(dist)))
    if n <= 0:
        return []
    tok = tok[:n]
    invalid = torch.as_tensor(mask[:n] == 2, device=tok.device)
    pooled = tok
    if not bool(invalid.all().item()):
        pooled = tok.clone()
        pooled[invalid] = -1.0e4
    arg = pooled.argmax(dim=0)
    wins = torch.zeros(n, dtype=torch.long, device=tok.device)
    wins.scatter_add_(0, arg, torch.ones(arg.shape[0], dtype=torch.long, device=tok.device))
    wins_np = wins.detach().cpu().numpy()
    cands = []
    for i in range(n):
        if int(mask[i]) != 0:
            continue
        if int(wins_np[i]) < int(min_wins):
            continue
        d = float(dist[i])
        if not np.isfinite(d) or d > float(max_dist_m):
            continue
        cands.append((-int(wins_np[i]), d, int(i)))
    cands.sort()
    k = len(cands) if int(max_k) <= 0 else int(max_k)
    return [i for _, _, i in cands[:k]]


def expand_pool_survivors(
    other_lp_models,
    partner_tokens: torch.Tensor,
    primary_idx: int,
    labels_star_pri: np.ndarray,
    partner_mask: np.ndarray,
    dist_m: np.ndarray,
    max_dist_m: float,
    min_wins: int,
    max_k: int,
) -> tuple[int, np.ndarray, list[int], list[int], int]:

    labels_star_pri = np.asarray(labels_star_pri, dtype=np.int64).reshape(4)
    survivors = select_pool_survivors(
        partner_tokens,
        partner_mask,
        dist_m,
        max_dist_m,
        min_wins,
        max_k,
    )
    if not survivors:
        return int(primary_idx), labels_star_pri, [], [], 1

    if int(primary_idx) in survivors:
        survivors = [int(primary_idx)] + [i for i in survivors if i != int(primary_idx)]
    base_pri = read_base_lp_preds(other_lp_models, partner_tokens, primary_idx)
    stars: list[list[int]] = []
    for oi in survivors:
        if int(oi) == int(primary_idx):
            stars.append([int(x) for x in labels_star_pri.tolist()])
        else:
            base_near = read_base_lp_preds(other_lp_models, partner_tokens, oi)
            stars.append(transfer_label_delta(labels_star_pri, base_pri, base_near))
    labels_4 = np.asarray(stars[0], dtype=np.int64)
    other_idx = [int(i) for i in survivors[1:]]
    other_labels: list[int] = []
    for star in stars[1:]:
        other_labels.extend(int(x) for x in star)
    return int(survivors[0]), labels_4, other_idx, other_labels, len(survivors)


def fusion_partner_tokens(policy, obs, masks=None):
    return _partner_tokens(policy, obs)


@torch.no_grad()
def evaluate_probe_chain(
    other_lp_models,
    partner_tokens: torch.Tensor,
    partner_delta: torch.Tensor,
    intervention_idx: int,
    labels_4: np.ndarray,
    control: str,
) -> dict:

    labels_sem = np.asarray(labels_4, dtype=np.int64).reshape(4)
    if control == "semantic":
        labels_ctrl = labels_sem.copy()
    else:
        labels_ctrl = None  # random: no semantic control target

    # Use first batch row (single controlled agent).
    tok0 = partner_tokens[0]
    delta0 = partner_delta[0]
    tok1 = tok0 + delta0
    idx = int(intervention_idx)

    match_base, match_int = [], []
    logit_gain_sem, logit_gain_ctrl = [], []
    match_ctrl_int = []
    pred_changed = []
    preds_base, preds_int = [], []

    for i, lp in enumerate(other_lp_models):
        t = int(labels_sem[i])
        x0 = tok0[idx].unsqueeze(0)
        x1 = tok1[idx].unsqueeze(0)
        logits0 = lp(x0).squeeze(0)
        logits1 = lp(x1).squeeze(0)
        p0 = int(logits0.argmax().item())
        p1 = int(logits1.argmax().item())
        preds_base.append(p0)
        preds_int.append(p1)
        match_base.append(float(p0 == t))
        match_int.append(float(p1 == t))
        logit_gain_sem.append(float((logits1[t] - logits0[t]).item()))
        pred_changed.append(float(p0 != p1))
        if labels_ctrl is not None:
            tc = int(labels_ctrl[i])
            match_ctrl_int.append(float(p1 == tc))
            logit_gain_ctrl.append(float((logits1[tc] - logits0[tc]).item()))

    sem_match_base = float(np.mean(match_base))
    sem_match_int = float(np.mean(match_int))
    n_label_changed = int(sum(int(p != t) for p, t in zip(preds_base, labels_sem)))
    out = {
        "lp_sem_match_base": sem_match_base,
        "lp_sem_match_int": sem_match_int,
        "lp_sem_logit_gain": float(np.mean(logit_gain_sem)),
        "lp_sem_match_gain": sem_match_int - sem_match_base,
        "lp_flipped": float(sem_match_int > sem_match_base),
        "lp_fully_matched_int": float(sem_match_int >= 1.0 - 1e-8),
        "lp_pred_changed": float(any(pred_changed)),
        "lp_base_preds": preds_base,  # consumed for CAP #2/#3; dropped before CSV
        "lp_n_label_changed": float(n_label_changed),
    }
    for h, p0, p1 in zip(FUTURE_STEPS, preds_base, preds_int):
        out[f"lp_base_pred_h{h}"] = int(p0)
        out[f"lp_int_pred_h{h}"] = int(p1)
    if labels_ctrl is not None:
        out["lp_ctrl_match_int"] = float(np.mean(match_ctrl_int))
        out["lp_ctrl_logit_gain"] = float(np.mean(logit_gain_ctrl))
    else:
        out["lp_ctrl_match_int"] = float("nan")
        out["lp_ctrl_logit_gain"] = float("nan")
    return out


def metrics_row_from_pair(
    sid: int,
    category: str,
    image_idx,
    intervene_step: int,
    args,
    control: str,
    base: dict,
    inter: dict,
    labels: np.ndarray,
    probe: dict | None = None,
    tgt_rel_xy: np.ndarray | None = None,
) -> dict:
    """Build one per-scene result row for a (baseline, intervened) pair."""
    row = {
        "scene_idx": sid,
        "category": category,
        "image_idx": image_idx if image_idx is not None else -1,
        "intervene_step": intervene_step,
        "horizon": args.horizon,
        "mode": args.mode,
        "persistent_k": args.persistent_k if args.mode == "persistent_k" else 1,
        "residual_renorm": 0,
        "inject_until_k": -1,
        "suppress_k": -1,
        "alpha": args.alpha,
        "control": control,
        "inject_target_trajectory": 0,
        "collision_orig": base["collision"],
        "collision_intervened": inter["collision"],
        "goal_progress_orig": base["goal_progress"],
        "goal_progress_intervened": inter["goal_progress"],
        "off_road_orig": base["off_road"],
        "off_road_intervened": inter["off_road"],
        "goal_orig": base["goal"],
        "goal_intervened": inter["goal"],
    }
    if category == "adaptiveness":
        labels_by_h = {h: int(labels[i]) for i, h in enumerate(FUTURE_STEPS)}
        # Prefer continuous ego-frame target (random-cells); else LP-class CF.
        use_cont = (
            tgt_rel_xy is not None
            and np.asarray(tgt_rel_xy).shape[0] >= len(FUTURE_STEPS)
            and np.isfinite(np.asarray(tgt_rel_xy, dtype=float)[: len(FUTURE_STEPS)]).all()
        )
        if use_cont:
            rel_by_h = {
                h: (
                    float(tgt_rel_xy[i, 0]),
                    float(tgt_rel_xy[i, 1]),
                )
                for i, h in enumerate(FUTURE_STEPS)
            }
            tgt_cf = build_continuous_target_traj(
                rel_by_h,
                ego_xy0=base["ego_xy0"],
                ego_yaw0=base["ego_yaw0"],
                horizon=args.horizon,
            )
            metric_kind = "continuous_tgt_ade"
        else:
            tgt_cf = build_counterfactual_target_traj(
                labels_by_h,
                ego_xy0=base["ego_xy0"],
                ego_yaw0=base["ego_yaw0"],
                horizon=args.horizon,
            )
            metric_kind = "counterfactual_xy_distance"
        H = min(len(base["traj_xy"]), len(inter["traj_xy"]), len(tgt_cf))
        ego_b = np.asarray(base["traj_xy"][:H], dtype=float)
        ego_i = np.asarray(inter["traj_xy"][:H], dtype=float)
        tgt = np.asarray(tgt_cf[:H], dtype=float)
        # Primary CAP = ADE(ego, tgt)_int - ADE(ego, tgt)_base
        ade_base = traj_ade(ego_b, tgt)
        ade_int = traj_ade(ego_i, tgt)
        cap_ade = (
            float(ade_int - ade_base)
            if np.isfinite(ade_int) and np.isfinite(ade_base)
            else float("nan")
        )
        row["ade_base_to_tgt"] = ade_base
        row["ade_int_to_tgt"] = ade_int
        row["cap_ade"] = cap_ade
        row["ade_base_to_int"] = traj_ade(ego_b, ego_i)
        row["clearance_metric_kind"] = metric_kind

        # Planning collision vs continuous/CF target (not on-sim partner).
        r_sum = half_diagonal(base["ego_length"], base["ego_width"]) + half_diagonal(
            base["ego_length"], base["ego_width"]
        )
        d_base = np.linalg.norm(ego_b - tgt, axis=-1)
        d_int = np.linalg.norm(ego_i - tgt, axis=-1)
        min_d_base = float(np.nanmin(d_base)) if len(d_base) else float("nan")
        min_d_int = float(np.nanmin(d_int)) if len(d_int) else float("nan")
        row["min_dist_base_to_tgt"] = min_d_base
        row["min_dist_int_to_tgt"] = min_d_int
        row["plan_coll_thresh_m"] = float(r_sum)
        row["plan_coll_base"] = (
            float(min_d_base < r_sum) if np.isfinite(min_d_base) else float("nan")
        )
        row["plan_coll_int"] = (
            float(min_d_int < r_sum) if np.isfinite(min_d_int) else float("nan")
        )
    if probe:
        probe_out = {k: v for k, v in probe.items() if k != "lp_base_preds"}
        row.update(probe_out)
    return row


def summarize_by_control(label_df: pd.DataFrame, per_scene: pd.DataFrame) -> pd.DataFrame:
    """Run category_summary separately for each control condition."""
    parts = []
    for ctrl, sub in per_scene.groupby("control", sort=False):
        merged = attach_rollout_metrics(label_df, sub)
        s = category_summary(merged)
        s.insert(0, "control", ctrl)
        a = sub[sub["category"] == "adaptiveness"]
        if len(a):
            if "cap_ade" in a.columns:
                s.loc[s["category"] == "adaptiveness", "cap_ade_mean"] = float(a["cap_ade"].mean())
            if "ade_base_to_int" in a.columns:
                s.loc[s["category"] == "adaptiveness", "ade_base_to_int_mean"] = float(
                    a["ade_base_to_int"].mean()
                )
            if "plan_coll_base" in a.columns:
                s.loc[s["category"] == "adaptiveness", "plan_coll_base_rate"] = float(
                    a["plan_coll_base"].mean()
                )
                s.loc[s["category"] == "adaptiveness", "plan_coll_int_rate"] = float(
                    a["plan_coll_int"].mean()
                )
            if "lp_flipped" in a.columns:
                s.loc[s["category"] == "adaptiveness", "lp_flip_rate"] = float(
                    a["lp_flipped"].mean()
                )
        r = sub[sub["category"] == "recovery"]
        if len(r):
            gpg = r["goal_progress_intervened"].astype(float) - r["goal_progress_orig"].astype(
                float
            )
            s.loc[s["category"] == "recovery", "gpg_mean"] = float(gpg.mean())
            s.loc[s["category"] == "recovery", "gpg_pos_rate"] = float((gpg > 0).mean())
            if "collision_orig" in r.columns:
                dcoll = r["collision_intervened"].astype(float) - r["collision_orig"].astype(float)
                s.loc[s["category"] == "recovery", "delta_collision_mean"] = float(dcoll.mean())
            if "off_road_orig" in r.columns:
                doff = r["off_road_intervened"].astype(float) - r["off_road_orig"].astype(float)
                s.loc[s["category"] == "recovery", "delta_off_road_mean"] = float(doff.mean())
            if "lp_flipped" in r.columns:
                s.loc[s["category"] == "recovery", "lp_flip_rate"] = float(r["lp_flipped"].mean())
        parts.append(s)
    if not parts:
        return pd.DataFrame()
    return pd.concat(parts, ignore_index=True)


def print_probe_behavior_chain(per_scene: pd.DataFrame, controls: list[str]) -> None:
    """Contrast CAP ADE conditioned on LP probe flip."""
    if "lp_flipped" not in per_scene.columns:
        return
    print("\n=== probe → CAP chain (by control) ===")
    rows = []
    for ctrl in controls:
        sub = per_scene[per_scene["control"] == ctrl]
        if not len(sub):
            continue
        row = {
            "control": ctrl,
            "n": len(sub),
            "lp_flip_rate": float(sub["lp_flipped"].mean()),
        }
        a = sub[sub["category"] == "adaptiveness"]
        if len(a) and "cap_ade" in a.columns:
            flipped = a[a["lp_flipped"] > 0.5]
            not_flip = a[a["lp_flipped"] <= 0.5]
            row["cap_ade_if_flipped"] = (
                float(flipped["cap_ade"].mean()) if len(flipped) else float("nan")
            )
            row["cap_ade_if_not"] = (
                float(not_flip["cap_ade"].mean()) if len(not_flip) else float("nan")
            )
        r = sub[sub["category"] == "recovery"]
        if len(r):
            flipped = r[r["lp_flipped"] > 0.5]
            not_flip = r[r["lp_flipped"] <= 0.5]
            row["gpg_if_flipped"] = (
                float(
                    (flipped["goal_progress_intervened"] - flipped["goal_progress_orig"]).mean()
                )
                if len(flipped)
                else float("nan")
            )
            row["gpg_if_not"] = (
                float(
                    (not_flip["goal_progress_intervened"] - not_flip["goal_progress_orig"]).mean()
                )
                if len(not_flip)
                else float("nan")
            )
        rows.append(row)
    if rows:
        print(pd.DataFrame(rows).round(4).to_string(index=False))

@torch.no_grad()
def step_policy_actions(
    env,
    policy,
    obs,
    dead_agent_mask,
    partner_delta=None,
    world_apply_mask=None,
    delta_agent_index=None,
    win_dims_only: bool = False,
):
    """Policy actions for alive controlled agents.

    partner_delta: None | (1, 127, D) | (W, 127, D)
    world_apply_mask: optional (W,) bool — worlds that receive the delta.
    delta_agent_index: optional (W,) long — only this agent receives the delta.
    """
    all_actions = torch.zeros(obs.shape[0], obs.shape[1], device="cuda").long()
    alive = ~dead_agent_mask
    if not alive.any():
        return all_actions
    world_ids, agent_ids = torch.where(alive)
    alive_obs = obs[alive]
    delta = None
    if partner_delta is not None:
        if partner_delta.shape[0] == 1:
            delta = partner_delta.expand(int(alive.sum().item()), -1, -1).clone()
        else:
            delta = partner_delta[world_ids].clone()
        if world_apply_mask is not None:
            apply = world_apply_mask[world_ids].to(dtype=delta.dtype).view(-1, 1, 1)
            delta = delta * apply
    if delta is not None and delta_agent_index is not None:
        is_ego = agent_ids == delta_agent_index[world_ids]
        delta = delta * is_ego.to(dtype=delta.dtype).view(-1, 1, 1)
    partner_invalid = None
    try:
        pm = env.get_partner_mask()
        if pm.dim() == 3:
            partner_invalid = pm[alive] == 2
        elif pm.dim() == 2:
            partner_invalid = pm[world_ids] == 2
    except Exception:
        partner_invalid = None
    if win_dims_only and delta is not None:
        tokens = _partner_tokens(policy, alive_obs)
        delta = restrict_delta_to_winning_dims(tokens, delta, partner_invalid)
    hidden = get_context_with_partner_delta(
        policy, alive_obs, partner_delta=delta, partner_invalid=partner_invalid
    )
    logits = policy.actor(hidden)
    actions, *_ = sample_logits(logits, action=None, deterministic=True)
    all_actions[alive] = actions
    return all_actions


def replace_controlled_with_policy(
    env,
    policy,
    obs,
    dead,
    expert_actions_t,
    partner_delta=None,
    world_apply_mask=None,
    world_skip=None,
    win_dims_only: bool = False,
):
    """Drive controlled agents with the deterministic policy.

    Uncontrolled agents keep ``expert_actions_t``. ``world_skip`` (W,) bool
    leaves those worlds entirely on the log.
    """
    actions = expert_actions_t.clone()
    dead_for_pol = dead.clone()
    if world_skip is not None:
        dead_for_pol = dead_for_pol.clone()
        dead_for_pol[world_skip] = True
    alive = (~dead_for_pol) & env.cont_agent_mask
    if not bool(alive.any().item()):
        return actions
    pol = step_policy_actions(
        env,
        policy,
        obs,
        dead_for_pol,
        partner_delta=partner_delta,
        world_apply_mask=world_apply_mask,
        delta_agent_index=primary_ego_index(env),
        win_dims_only=win_dims_only,
    )
    if pol.dim() == 2 and actions.dim() == 3:
        pol = env.action_keys_tensor[pol.long()]
    actions[alive] = pol[alive]
    return actions


def primary_ego_index(env) -> torch.Tensor:
    """First controlled agent in each world. Shape (W,), -1 if none.

    With ``max_cont_agents=1`` this is the only controlled car. With every
    vehicle controlled, it stays the same car so metrics and the partner
    delta are not spread across the fleet.
    """
    mask = env.cont_agent_mask
    has = mask.any(dim=1)
    first = mask.long().argmax(dim=1)
    idx = torch.full((mask.shape[0],), -1, device=mask.device, dtype=torch.long)
    idx[has] = first[has]
    return idx


def ego_pose(env, world_idx: int = 0):
    """Return ego (xy, yaw, length, width) for controlled agent in one world."""
    st = env.get_global_state()
    mask = env.cont_agent_mask.clone()
    world_filter = torch.zeros_like(mask)
    world_filter[world_idx] = True
    mask = mask & world_filter
    if not mask.any():
        mask = env.cont_agent_mask.clone()
        mask[:] = False
        w, a = torch.where(env.cont_agent_mask)
        if len(w):
            mask[w[0], a[0]] = True
    xy = torch.stack((st.pos_x, st.pos_y), dim=-1)[mask]
    yaw = st.rotation_angle[mask]
    length = torch.full((xy.shape[0],), 4.5, device=xy.device)
    width = torch.full((xy.shape[0],), 2.0, device=xy.device)
    if hasattr(st, "vehicle_length"):
        length = st.vehicle_length[mask]
    if hasattr(st, "vehicle_width"):
        width = st.vehicle_width[mask]
    return (
        xy.detach().cpu().numpy(),
        yaw.detach().cpu().numpy(),
        float(length[0].item()) if len(length) else 4.5,
        float(width[0].item()) if len(width) else 2.0,
    )


def ego_poses_all_worlds(env):
    """Per-world controlled-ego pose lists (None if no controlled agent)."""
    W = env.cont_agent_mask.shape[0]
    out = []
    for w in range(W):
        if not env.cont_agent_mask[w].any():
            out.append(None)
            continue
        xy, yaw, L, Wd = ego_pose(env, world_idx=w)
        if len(xy) == 0:
            out.append(None)
        else:
            out.append((xy[0].copy(), float(yaw[0]), L, Wd))
    return out


@torch.no_grad()
def rollout_batch(
    env,
    policy,
    expert_actions,
    intervene_steps,
    horizon: int,
    partner_deltas,  # None or (W, 127, D)
    mode: str,
    persistent_k: int,
    continue_flags,
    valid_worlds,
    win_dims_only: bool = False,
):

    W = int(expert_actions.shape[0])
    device = "cuda"
    intervene = torch.as_tensor(intervene_steps, device=device, dtype=torch.long)
    cont = torch.as_tensor(continue_flags, device=device, dtype=torch.bool)
    valid = torch.as_tensor(valid_worlds, device=device, dtype=torch.bool)

    obs = env.reset()
    dead = ~env.cont_agent_mask.clone()
    ego_index = primary_ego_index(env)

    traj_xy = [[] for _ in range(W)]
    traj_yaw = [[] for _ in range(W)]
    ego_xy0 = [None] * W
    ego_yaw0 = [None] * W
    ego_LW = [(4.5, 2.0)] * W
    off_road = np.zeros(W, dtype=np.float64)
    veh_coll = np.zeros(W, dtype=np.float64)
    goal = np.zeros(W, dtype=np.float64)
    init_goal = [None] * W
    dist_last = [None] * W
    branch_tokens = [None] * W
    branch_partner_dist = [None] * W
    branch_partner_valid = [None] * W
    branch_partner_mask = [None] * W
    branched = torch.zeros(W, dtype=torch.bool, device=device)
    done_world = ~valid  # padding worlds finished immediately

    ep_len = int(env.episode_len)
    for t in range(ep_len):
        # Check early-exit sparsely to avoid a CUDA sync every sim step.
        if (t & 3) == 3 or t + 1 >= ep_len:
            if bool(done_world.all().item()):
                break

        local_k = t - intervene  # (W,)
        in_prefix = (t < intervene) & (~done_world)
        in_policy = (t >= intervene) & (~done_world) & valid

        # Snapshot branch obs (first policy decision time) before stepping.
        hit = in_policy & (~branched) & (local_k == 0)
        if hit.any():
            partner_mask = env.get_partner_mask().to(device)
            partner_pos = env.get_partner_pos()  # normalized relative XY
            for w in torch.where(hit)[0].tolist():
                a0 = int(ego_index[w].item())
                if a0 < 0 or bool(dead[w, a0].item()):
                    branched[w] = True
                    continue
                alive_w = torch.zeros_like(dead[w])
                alive_w[a0] = True
                full_alive = torch.zeros_like(dead)
                full_alive[w] = alive_w
                try:
                    branch_tokens[w] = fusion_partner_tokens(
                        policy, obs[full_alive]
                    )
                except Exception:
                    branch_tokens[w] = None
                # Partner distances (meters) for nearby expansion.
                try:
                    # partner_pos: [W, A, 127, 2] or [W, 127, 2] depending on API
                    pp = partner_pos[w]
                    pm = partner_mask[w]
                    if pp.dim() == 3:
                        pp = pp[a0]
                        pm = pm[a0]
                    dist = (
                        torch.linalg.norm(pp.float(), dim=-1) * float(MAX_REL_AGENT_POS)
                    )
                    # mask: 0=partner, 1=static, 2=non-exist
                    branch_partner_dist[w] = dist.detach().cpu().numpy()
                    branch_partner_valid[w] = (pm == 0).detach().cpu().numpy()
                    branch_partner_mask[w] = pm.detach().cpu().numpy()
                except Exception:
                    branch_partner_dist[w] = None
                    branch_partner_valid[w] = None
                    branch_partner_mask[w] = None
                pose = ego_pose(env, world_idx=w)
                if len(pose[0]):
                    ego_xy0[w] = pose[0][0].copy()
                    ego_yaw0[w] = float(pose[1][0])
                    ego_LW[w] = (pose[2], pose[3])
                poss0 = obs[full_alive][:, 3:5]
                ig = torch.linalg.norm(poss0, dim=-1).clamp(min=1e-6)
                init_goal[w] = ig
                dist_last[w] = ig.clone()
                branched[w] = True

        actions = expert_actions[:, :, t].clone()
        apply_delta = torch.zeros(W, dtype=torch.bool, device=device)
        partner_delta_step = None
        if in_policy.any() and partner_deltas is not None:
            partner_delta_step = partner_deltas
            if mode == "single_step":
                apply_delta = in_policy & (local_k == 0)
            else:
                apply_delta = in_policy & (local_k >= 0) & (local_k < persistent_k)
        actions = replace_controlled_with_policy(
            env,
            policy,
            obs,
            dead,
            actions,
            partner_delta=partner_delta_step,
            world_apply_mask=apply_delta if partner_delta_step is not None else None,
            world_skip=done_world | (~valid),
            win_dims_only=win_dims_only,
        )

        env.step_dynamics(actions)
        obs = env.get_obs()
        infos = env.get_infos()
        dones = env.get_dones()
        dead = torch.logical_or(dead, dones)

        poses = ego_poses_all_worlds(env)
        for w in range(W):
            if not valid_worlds[w] or done_world[w]:
                continue
            lk = int(t - intervene_steps[w])
            if 0 <= lk < horizon and poses[w] is not None:
                traj_xy[w].append(poses[w][0])
                traj_yaw[w].append(poses[w][1])

            a0 = int(ego_index[w].item())
            ego_alive = a0 >= 0 and not bool(dead[w, a0].item())
            alive_w = torch.zeros_like(dead[w])
            if ego_alive:
                alive_w[a0] = True
            if alive_w.any():
                off_road[w] = min(
                    1.0,
                    off_road[w]
                    + float(infos.off_road[w][alive_w].float().max().item()),
                )
                veh_coll[w] = min(
                    1.0,
                    veh_coll[w]
                    + float(infos.collided[w][alive_w].float().max().item()),
                )
                goal[w] = min(
                    1.0,
                    goal[w]
                    + float(infos.goal_achieved[w][alive_w].float().max().item()),
                )
                if init_goal[w] is not None:
                    # obs rows for this world's controlled agents
                    full_alive = torch.zeros_like(dead)
                    full_alive[w] = alive_w
                    if full_alive.any():
                        poss = obs[full_alive][:, 3:5]
                        dist_last[w] = torch.linalg.norm(poss, dim=-1)

            # Completion: after this step at time t
            pol_steps = lk + 1 if lk >= 0 else 0
            max_pol = ep_len - intervene_steps[w]
            if lk >= 0:
                ego_done = a0 < 0 or bool(dead[w, a0].item())
                if continue_flags[w]:
                    if pol_steps >= max_pol or ego_done:
                        done_world[w] = True
                else:
                    if pol_steps >= horizon or ego_done:
                        done_world[w] = True
            # If never had controlled agent
            if not env.cont_agent_mask[w].any():
                done_world[w] = True

    results = []
    for w in range(W):
        if not valid_worlds[w]:
            results.append(None)
            continue
        if ego_xy0[w] is None:
            # Never reached branch / no agent
            results.append(None)
            continue
        if not traj_xy[w]:
            traj_xy[w] = [ego_xy0[w].copy()]
            traj_yaw[w] = [float(ego_yaw0[w])]
        if dist_last[w] is None or init_goal[w] is None:
            gp = 0.0
        else:
            gp = float((1.0 - (dist_last[w] / init_goal[w])).clamp(0, 1).mean().item())
        if goal[w] >= 1.0:
            gp = 1.0
        L, Wd = ego_LW[w]
        results.append(
            {
                "traj_xy": np.stack(traj_xy[w], axis=0),
                "traj_yaw": np.asarray(traj_yaw[w], dtype=float),
                "ego_xy0": ego_xy0[w],
                "ego_yaw0": float(ego_yaw0[w]),
                "ego_length": L,
                "ego_width": Wd,
                "off_road": float(off_road[w]),
                "veh_collision": float(veh_coll[w]),
                "collision": float(off_road[w] + veh_coll[w]),
                "goal": float(goal[w]),
                "goal_progress": gp,
                "partner_dist_m": branch_partner_dist[w],
                "partner_valid": branch_partner_valid[w],
                "partner_mask": branch_partner_mask[w],
            }
        )
    return results, branch_tokens


def make_env(data_root, scene_ids, env_config, batch_size=32, max_cont_agents=1):

    if not scene_ids:
        raise ValueError("scene_ids must be non-empty")
    batch_size = int(batch_size)
    if batch_size < 1:
        raise ValueError("batch_size must be >= 1")
    flat = [int(s) for s in scene_ids]
    pad_n = (-len(flat)) % batch_size
    if pad_n:
        flat = flat + [flat[-1]] * pad_n
    loader = SceneDataLoader(
        root=data_root,
        batch_size=batch_size,
        dataset_size=max(flat) + 1,
        sample_with_replacement=False,
        shuffle=False,
        scene_nums=flat,
    )
    return GPUDriveTorchEnv(
        config=env_config,
        data_loader=loader,
        max_cont_agents=int(max_cont_agents),
        device="cuda",
        render_config=RenderConfig(),
        action_type="discrete",
    ), flat, pad_n


def parse_args():
    p = argparse.ArgumentParser("Paired intervention rollouts")
    p.add_argument("--dataset", "-d", type=str, default="validation")
    p.add_argument("--csv-path", "-cp", type=str, default="/data/after_cvpr/intervention.csv")
    p.add_argument(
        "--others-csv",
        type=str,
        default="/data/after_cvpr/intervention_others.csv",
    )
    p.add_argument(
        "--tgt-debug-csv",
        type=str,
        default="",
        help=(
            "Optional auto-label debug CSV with tgt_h{10,20,30,40}_{x,y} continuous "
            "ego-frame targets for ADE CAP (random-cells)."
        ),
    )
    p.add_argument("--start-idx", "-s", type=int, default=0)
    p.add_argument("--num-scenes", "-n", type=int, default=None)
    p.add_argument(
        "--categories",
        nargs="+",
        default=["adaptiveness", "recovery"],
    )
    p.add_argument("--model-path", "-mp", type=str, default="/data/after_cvpr/rl/scene_10000")
    p.add_argument("--model-name", "-mn", type=str, default="", help="Checkpoint stem under model-path (auto-detect if empty)")
    p.add_argument("--lp-model-name", type=str, default="pos_lp")
    p.add_argument("--config-path", type=str, default="baselines/ppo/config/ppo_base_puffer.yaml")
    p.add_argument("--seed", type=int, default=3)
    p.add_argument(
        "--intervene-step",
        type=int,
        default=0,
        help="Fallback branch timestep if CSV image_idx is missing. "
        "Normally use image_idx * 3 per scene.",
    )
    p.add_argument("--horizon", type=int, default=40)
    p.add_argument(
        "--mode",
        choices=["single_step", "persistent_k"],
        default="persistent_k",
        help="single_step applies the edit once. persistent_k reapplies it for K steps.",
    )
    p.add_argument(
        "--alpha",
        type=float,
        default=ALPHA_DEFAULT,
        help="LP weight scale for partner embed intervention.",
    )
    p.add_argument(
        "--persistent-k",
        type=int,
        default=10,
        help="Re-apply the probe delta for this many steps when mode=persistent_k.",
    )
    p.add_argument(
        "--early-h",
        type=int,
        default=10,
        help="Horizon (steps after branch) for early min-CAP variant.",
    )
    p.add_argument(
        "--scene-batch",
        type=int,
        default=32,
        help="Distinct scenes per Madrona batch (parallel worlds). Default 32.",
    )
    p.add_argument(
        "--max-cont-agents",
        type=int,
        default=1,
        help="Controlled agents per scene. 128 matches probe-training self-play.",
    )
    p.add_argument(
        "--control",
        choices=["semantic", "random"],
        default=None,
        help="Single control. If omitted, runs all --controls.",
    )
    p.add_argument(
        "--controls",
        nargs="+",
        choices=["semantic", "random"],
        default=["semantic", "random"],
        help="Controls to run. Ignored if --control is set.",
    )
    p.add_argument("--intervention-reduce", choices=["mean", "sum", "one"], default="mean")
    p.add_argument(
        "--nearby-max-dist",
        type=float,
        default=50.0,
        help="Max distance (m) for --pool-survivors partners.",
    )
    p.add_argument(
        "--pool-survivors",
        action="store_true",
        help="Edit every nearby partner that wins max-pool dimensions, "
        "instead of only the labeled slot. The primary label shift is "
        "transferred onto those slots.",
    )
    p.add_argument(
        "--pool-survivor-k",
        type=int,
        default=4,
        help="Max nearby pool survivors to edit when --pool-survivors is set.",
    )
    p.add_argument(
        "--pool-survivor-min-wins",
        type=int,
        default=1,
        help="Minimum max-pool dimensions a nearby partner must win to be edited.",
    )
    p.add_argument(
        "--win-dims-only",
        action="store_true",
        help="Add the label delta only on embedding dims that slot already wins. "
        "Negative components are clipped so the slot keeps those dims.",
    )
    p.add_argument(
        "--continue-episode",
        action="store_true",
        help="After local horizon, keep rolling to episode end (full driving metrics).",
    )
    p.add_argument(
        "--out-csv",
        type=str,
        default=None,
        help="Per-scene CSV. Default: /data/full_version/intervention_paired_rollout_a{alpha}_k{K}.csv",
    )
    p.add_argument(
        "--out-summary",
        type=str,
        default=None,
        help="Summary CSV. Default: /data/full_version/intervention_paired_summary_a{alpha}_k{K}.csv",
    )
    return p.parse_args()


def _alpha_k_tag(alpha: float, persistent_k: int) -> str:
    a = f"{float(alpha):g}".replace(".", "p")
    return f"a{a}_k{int(persistent_k)}"


def _default_out_paths(alpha: float, persistent_k: int) -> tuple[str, str]:
    tag = _alpha_k_tag(alpha, persistent_k)
    root = "/data/after_cvpr"
    return (
        f"{root}/intervention_paired_rollout_{tag}.csv",
        f"{root}/intervention_paired_summary_{tag}.csv",
    )


def main():
    args = parse_args()

    if args.out_csv is None or args.out_summary is None:
        def_csv, def_sum = _default_out_paths(args.alpha, args.persistent_k)
        if args.out_csv is None:
            args.out_csv = def_csv
        if args.out_summary is None:
            args.out_summary = def_sum

    controls = [args.control] if args.control is not None else list(args.controls)
    print(f"controls: {controls}  alpha={args.alpha}  mode={args.mode}")
    print(f"persistent_k={args.persistent_k}")
    if args.pool_survivors:
        print(
            f"pool_survivors=True  k={args.pool_survivor_k}  "
            f"min_wins={args.pool_survivor_min_wins}  "
            f"max_dist={args.nearby_max_dist}m"
        )
    print(f"scene_batch: {args.scene_batch}")
    if args.win_dims_only:
        print("win_dims_only=True")
    print(f"out_csv: {args.out_csv}")
    print(f"out_summary: {args.out_summary}")

    label_df = load_and_normalize(args.csv_path, args.start_idx, args.num_scenes)
    eval_df = label_df[label_df["category"].isin(args.categories)].copy()
    scene_ids = eval_df["scene_idx"].astype(int).tolist()
    if not scene_ids:
        raise SystemExit(f"No scenes for categories={args.categories}")

    raw = pd.read_csv(args.csv_path)
    others = pd.read_csv(args.others_csv)
    # Optional continuous targets from random-cells debug CSV.
    tgt_by_sid: dict[int, np.ndarray] = {}
    tgt_path = str(getattr(args, "tgt_debug_csv", "") or "").strip()
    if tgt_path and os.path.exists(tgt_path):
        tdf = pd.read_csv(tgt_path)
        for _, tr in tdf.iterrows():
            if str(tr.get("type", "")).strip().lower() not in ("i", "adaptiveness"):
                continue
            sid = int(tr["scene_idx"])
            arr = np.zeros((len(FUTURE_STEPS), 2), dtype=float)
            ok = True
            for i, h in enumerate(FUTURE_STEPS):
                for j, ax in enumerate(("x", "y")):
                    col = f"tgt_h{h}_{ax}"
                    if col not in tdf.columns or not np.isfinite(tr[col]):
                        ok = False
                        break
                    arr[i, j] = float(tr[col])
                if not ok:
                    break
            if ok:
                tgt_by_sid[sid] = arr
        print(f"continuous tgt loaded: {len(tgt_by_sid)} adaptiveness scenes from {tgt_path}")
    # Pad others to raw length
    if len(others) < len(raw):
        pad = pd.DataFrame(
            {
                "intervention_idx_0": [-1] * (len(raw) - len(others)),
                "intervention_idx_1": [-1] * (len(raw) - len(others)),
                "intervention_idx_2": [-1] * (len(raw) - len(others)),
                **{f"step{h}_{j}": [0] * (len(raw) - len(others)) for j in range(3) for h in FUTURE_STEPS},
            }
        )
        others = pd.concat([others, pad], ignore_index=True)

    model_name = args.model_name
    if not model_name:
        lp_dir = os.path.join(args.model_path, "other_linear_prob")
        cands = sorted(os.listdir(lp_dir)) if os.path.isdir(lp_dir) else []
        if not cands:
            raise SystemExit(f"No LP dirs under {lp_dir}; pass --model-name")
        model_name = cands[-1]
        print(f"auto model_name: {model_name}")
    model_stem = model_name.replace(".pth", "").replace(".pt", "")
    model_file = model_name if model_name.endswith((".pt", ".pth")) else f"{model_name}.pt"
    model_path = os.path.join(args.model_path, model_file)
    if not os.path.exists(model_path):
        alt = os.path.join(args.model_path, f"{model_stem}.pt")
        if os.path.exists(alt):
            model_path = alt
    print(f"model: {model_path}")
    policy = load_rl_policy(model_path, args.config_path)

    lp_root = os.path.join(args.model_path, "other_linear_prob", model_stem)
    other_lps = []
    for h in FUTURE_STEPS:
        path = os.path.join(lp_root, f"seed{args.seed}", f"{args.lp_model_name}_{h}.pth")
        if not os.path.exists(path):
            path = os.path.join(lp_root, f"seed{args.seed}", f"pos_lp_{h}.pth")
        print(f"  other LP h={h}: {path}")
        m = torch.load(path, weights_only=False).to("cuda")
        m.eval()
        other_lps.append(m)

    env_config = EnvConfig(
        dynamics_model="classic",
        collision_behavior="ignore",
        steer_actions=torch.round(torch.linspace(-torch.pi, torch.pi, 13), decimals=3),
        accel_actions=torch.round(torch.linspace(-4.0, 4.0, 7), decimals=3),
        num_stack=1,
    )

    rows = []
    data_root = f"/data/full_version/data/{args.dataset}/"
    cat_map = eval_df.set_index("scene_idx")["category"].to_dict()

    B = int(args.scene_batch)
    env, flat_ids, pad_n = make_env(
        data_root, scene_ids, env_config, batch_size=B, max_cont_agents=int(args.max_cont_agents)
    )
    n_batches = len(flat_ids) // B
    print(f"scenes={len(scene_ids)}  batches={n_batches}  pad_slots={pad_n}")

    def _scene_meta(sid: int):
        idx = int(raw.loc[sid, "intervention_idx"]) if sid < len(raw) else 0
        labels = np.array(
            [int(raw.loc[sid, f"step{h}"]) for h in FUTURE_STEPS], dtype=np.int64
        )
        oidx = [
            int(others.loc[sid, f"intervention_idx_{j}"]) if sid < len(others) else -1
            for j in range(3)
        ]
        olabels = []
        for j in range(3):
            for h in FUTURE_STEPS:
                col = f"step{h}_{j}"
                olabels.append(
                    int(others.loc[sid, col])
                    if sid < len(others) and col in others.columns
                    else 0
                )
        image_idx = None
        if sid < len(raw) and "image_idx" in raw.columns:
            raw_img = raw.loc[sid, "image_idx"]
            if pd.notna(raw_img):
                image_idx = int(raw_img)
        intervene_step = (
            image_idx * 3 if image_idx is not None else int(args.intervene_step)
        )
        continue_ep = args.continue_episode or (cat_map.get(sid) == "recovery")
        return {
            "sid": sid,
            "idx": idx,
            "labels": labels,
            "oidx": oidx,
            "olabels": olabels,
            "image_idx": image_idx,
            "intervene_step": intervene_step,
            "continue_ep": continue_ep,
            "category": cat_map.get(sid, "not_related"),
        }

    for bi in tqdm(range(n_batches), desc="batches"):
        batch_sids = flat_ids[bi * B : (bi + 1) * B]
        # Padding only on the last batch: repeated trailing ids are invalid.
        if bi == n_batches - 1 and pad_n:
            valid = [True] * (B - pad_n) + [False] * pad_n
        else:
            valid = [True] * B

        metas = [_scene_meta(sid) for sid in batch_sids]
        expert_actions, *_ = env.get_expert_actions()
        intervene_steps = [m["intervene_step"] for m in metas]
        continue_flags = [m["continue_ep"] for m in metas]

        # Baseline (no delta). Branch tokens feed the pool-survivor edit.
        bases, base_toks = rollout_batch(
            env,
            policy,
            expert_actions,
            intervene_steps,
            args.horizon,
            partner_deltas=None,
            mode="persistent_k",
            persistent_k=args.persistent_k,
            continue_flags=continue_flags,
            valid_worlds=valid,
        )

        for control in controls:
            probe_deltas = []  # per-world (1,127,D) used for LP chain at branch
            probe_idxs = []
            probe_labels = []
            nearby_ns = []

            def _resolve_edit(w, m):
                """Return (idx, labels, oidx, olabels, n_edited)."""
                tok = base_toks[w]
                base_res = bases[w]
                if (
                    args.pool_survivors
                    and tok is not None
                    and base_res is not None
                    and base_res.get("partner_mask") is not None
                    and base_res.get("partner_dist_m") is not None
                ):
                    return expand_pool_survivors(
                        other_lps,
                        tok,
                        primary_idx=m["idx"],
                        labels_star_pri=m["labels"],
                        partner_mask=base_res["partner_mask"],
                        dist_m=base_res["partner_dist_m"],
                        max_dist_m=args.nearby_max_dist,
                        min_wins=args.pool_survivor_min_wins,
                        max_k=args.pool_survivor_k,
                    )
                n_csv = int(
                    sum(1 for x in m["oidx"] if x is not None and int(x) >= 0)
                )
                return m["idx"], m["labels"], m["oidx"], m["olabels"], n_csv

            deltas = []
            for w, m in enumerate(metas):
                idx, labels, oidx, olabels, nb = _resolve_edit(w, m)
                nearby_ns.append(nb)
                probe_idxs.append(int(idx))
                probe_labels.append(np.asarray(labels, dtype=np.int64).reshape(4))
                d = build_probe_delta(
                    other_lps,
                    intervention_idx=idx,
                    labels_4=labels,
                    other_indices=oidx,
                    other_labels_12=olabels,
                    mode=args.intervention_reduce,
                    control=control,
                    device="cuda",
                    seed=int(m["sid"]) * 1009 + 17,
                    alpha=args.alpha,
                )
                deltas.append(d.squeeze(0))
                probe_deltas.append(d)
            partner_deltas = torch.stack(deltas, dim=0)  # (B, 127, D)

            inters, branch_toks = rollout_batch(
                env,
                policy,
                expert_actions,
                intervene_steps,
                args.horizon,
                partner_deltas=partner_deltas,
                mode=args.mode,
                persistent_k=args.persistent_k,
                continue_flags=continue_flags,
                valid_worlds=valid,
                win_dims_only=bool(args.win_dims_only),
            )

            for w in range(B):
                if not valid[w]:
                    continue
                base = bases[w]
                inter = inters[w]
                if base is None or inter is None:
                    continue
                m = metas[w]
                if not np.allclose(base["ego_xy0"], inter["ego_xy0"], atol=1e-3):
                    print(
                        f"[warn] scene {m['sid']} control={control}: ego_xy0 mismatch"
                    )
                probe = {}
                # Prefer baseline branch tokens (identical prefix); fallback to int.
                tok = base_toks[w] if base_toks[w] is not None else branch_toks[w]
                if tok is not None and w < len(probe_deltas):
                    pidx = probe_idxs[w] if w < len(probe_idxs) else m["idx"]
                    plab = probe_labels[w] if w < len(probe_labels) else m["labels"]
                    probe = evaluate_probe_chain(
                        other_lps,
                        tok,
                        probe_deltas[w],
                        intervention_idx=pidx,
                        labels_4=plab,
                        control=control,
                    )
                row = metrics_row_from_pair(
                    m["sid"],
                    m["category"],
                    m["image_idx"],
                    m["intervene_step"],
                    args,
                    control,
                    base,
                    inter,
                    m["labels"],
                    probe=probe,
                    tgt_rel_xy=tgt_by_sid.get(int(m["sid"])),
                )
                if w < len(nearby_ns):
                    row["nearby_n"] = nearby_ns[w]
                rows.append(row)

        if bi != n_batches - 1:
            env.swap_data_batch()

    env.close()
    del env
    torch.cuda.empty_cache()

    per_scene = pd.DataFrame(rows)
    if len(per_scene):
        per_scene = per_scene.sort_values(["control", "scene_idx"]).reset_index(drop=True)
    out_dir = os.path.dirname(args.out_csv)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    per_scene.to_csv(args.out_csv, index=False)

    summary = summarize_by_control(label_df, per_scene) if len(per_scene) else pd.DataFrame()
    summary.to_csv(args.out_summary, index=False)
    print("=== paired intervention summary (by control) ===")
    print(summary.to_string(index=False))

    # Compact paper-metric contrast
    if len(per_scene) and "cap_ade" in per_scene.columns:
        a = per_scene[per_scene["category"] == "adaptiveness"]
        if len(a):
            print("\n=== adaptiveness (paper metrics) ===")
            named = dict(
                n=("scene_idx", "count"),
                cap_ade=("cap_ade", "mean"),
                ade_base_to_int=("ade_base_to_int", "mean"),
                plan_coll_base=("plan_coll_base", "mean"),
                plan_coll_int=("plan_coll_int", "mean"),
            )
            if "lp_flipped" in a.columns:
                named["lp_flip_rate"] = ("lp_flipped", "mean")
            named = {k: v for k, v in named.items() if v[0] in a.columns or k == "n"}
            cmp = (
                a.groupby("control")
                .agg(**named)
                .reindex([c for c in controls if c in set(a["control"])])
            )
            print(cmp.round(4).to_string())
            print("(CAP ADE / ADE(base,int) / plan-coll vs tgt / LP flip)")

    if len(per_scene) and "goal_progress_orig" in per_scene.columns:
        r = per_scene[per_scene["category"] == "recovery"]
        if len(r):
            print("\n=== recovery (paper metrics) ===")
            r = r.copy()
            r["gpg"] = r["goal_progress_intervened"].astype(float) - r[
                "goal_progress_orig"
            ].astype(float)
            named = dict(n=("scene_idx", "count"), gpg=("gpg", "mean"))
            if "collision_orig" in r.columns:
                r["dcoll"] = r["collision_intervened"].astype(float) - r["collision_orig"].astype(
                    float
                )
                named["delta_coll"] = ("dcoll", "mean")
            if "off_road_orig" in r.columns:
                r["doff"] = r["off_road_intervened"].astype(float) - r["off_road_orig"].astype(float)
                named["delta_off"] = ("doff", "mean")
            cmp = (
                r.groupby("control")
                .agg(**named)
                .reindex([c for c in controls if c in set(r["control"])])
            )
            print(cmp.round(4).to_string())

    if len(per_scene):
        print_probe_behavior_chain(per_scene, controls)

    print(f"\nwrote per-scene: {args.out_csv}")
    print(f"wrote summary:   {args.out_summary}")


if __name__ == "__main__":
    main()
