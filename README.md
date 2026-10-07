What Probing Reveals about Autonomous Driving: Linking Internal Prediction Errors to Ego Planning
========
[![Paper](https://img.shields.io/badge/arXiv-2606.31106-b31b1b.svg)](https://arxiv.org/abs/2606.31106)

Deeper analysis of autonomous driving policies in GPUDrive.
This repository is forked from [gpudrive](https://github.com/Emerge-Lab/gpudrive).

The paper experiments run in this order: train BC and RL, fit linear probes, measure partner removal (random, then near versus far), then run the intervention (labels, then paired rollouts).

## Installation

Follow the [GPUDrive install instructions](https://github.com/Emerge-Lab/gpudrive). Also install `einops`, `scikit-learn`, `seaborn`, and `mediapy`. `jaxlib==0.6.0` is optional.

WandB runs read `private.yaml`:

```yaml
wandb_key: <YOUR_API_KEY>
main_project: <IL_PROJECT>
lp_project: <LINEAR_PROBING_PROJECT>
entity: <YOUR_WANDB_ENTITY>
```

## 1. Policies

### Behavioral cloning

Build `(state, action)` pairs with `num_stack=1`. Stacking is done in the dataloader.

```bash
python gpudrive/integrations/il/storage.py --dataset-size <NUM_SCENE> --dataset training
python gpudrive/integrations/il/data_concat.py --scene <NUM_SCENE> --num-scene <NUM_SCENE> --dataset training
```

Train from `baselines/il/config/il.yaml`:

```bash
python baselines/il/il.py --use-wandb
```

Checkpoints land in `<base_path>/<model_path>/<sweep_name>`.

### Reinforcement learning

```bash
python baselines/ppo/ppo_pufferlib.py baselines/ppo/config/ppo_base_puffer.yaml
```

Scene count is `k_unique_scenes` in that config. The reported RL checkpoint is the scene-10000 run under `/YOUR/DATA/DIRECTORY`.

## 2. Linear probes

Probes read the partner token before pooling and predict the future at horizons 10, 20, 30, and 40. Ego and other probes are trained separately (`exp: ego` or `exp: other` in the LP config).

BC features and training:

```bash
python gpudrive/integrations/il/storage.py --dataset-size <NUM_SCENE> --dataset validation
python gpudrive/integrations/il/data_concat.py --scene <NUM_SCENE> --num-scene <NUM_SCENE> --dataset validation
python baselines/il/linear_probing.py --use-wandb
```

RL features and training. `run_storage_scenes.sh` dumps training and validation, then concatenates them.

```bash
bash gpudrive/integrations/rl/run_storage_scenes.sh <NUM_SCENE> <GPU_ID>
python gpudrive/integrations/rl/run_lp.py --use-wandb
```

RL probe settings are in `gpudrive/integrations/rl/lp.yaml`. BC probe settings are in `baselines/il/config/lp.yaml`.

## 3. Partner removal

Random removal drops a fraction of partners. Near removal drops the closest partners first. Far removal drops the farthest first. Ratios are 0.2, 0.4, 0.6, 0.8, and 1.0. Endpoints at 0.0 and 1.0 are taken from the existing removal CSVs when plotting.

BC, log replay:

```bash
bash baselines/il/test/partner_ratio.sh <BATCH_SIZE> <DATASET_SIZE> <SWEEP_NAME> <GPU_ID>
bash baselines/il/test/near_far_ratio.sh <BATCH_SIZE> <DATASET_SIZE> <SWEEP_NAME> <GPU_ID>
```

RL, self-play. Pass `--nearest-first` for the near sweep. Omit it for the far sweep.

```bash
bash gpudrive/integrations/rl/test/partner_ratio.sh <BATCH_SIZE> <DATASET_SIZE> <SWEEP_NAME> <GPU_ID>
python gpudrive/integrations/rl/test/run_simulate_mask_far_partners.py \
  --sweep-name <SWEEP_NAME> --dataset-size <DATASET_SIZE> --remove-perc 0.2 --nearest-first
```

## 4. Intervention

Each policy has two entry points under `gpudrive/integrations/{il,rl}/figure/`:

| File | Role |
|---|---|
| `intervention_auto_label.py` | Label each scene `i` (adaptiveness), `r` (recovery), or `n` (not related). |
| `intervention_paired_rollout.py` | Roll out baseline, semantic, and norm-matched random edits. |

`intervention_metrics.py` is imported by the rollout. It defines CAP and GPG.

Label CSVs use the scene index as the row index.

| Column | Meaning |
|---|---|
| `intervention_idx` | Partner slot that receives the label. |
| `step10`, `step20`, `step30`, `step40` | LP class of that partner at each horizon, in `[0, 63]`. |
| `type` | `i`, `r`, or `n`. |
| `image_idx` | Branch frame. The simulator step is `image_idx * 3`. |
| `done`, `label_done` | Label bookkeeping flags. |

`intervention_others.csv` stores up to three extra partner slots (`intervention_idx_{0,1,2}` and `step{h}_{j}`).

Adaptiveness copies the ego plan onto an overlapping partner. Recovery copies that partner's current probe prediction. BC labels are collected during expert playback. RL labels are collected in self-play (`--max-cont-agents 128`).

On adaptiveness scenes, CAP is `ADE(ego intervened, target) - ADE(ego baseline, target)` in meters. Success is CAP > 0. On recovery scenes, GPG is goal progress after the edit minus goal progress on the baseline. Success is GPG > 0. The semantic edit is reapplied for K steps. The random edit matches the semantic edit in L2 norm on each edited slot.

### BC

α = 0.5, K = 10. One labeled partner is edited.

```bash
python gpudrive/integrations/il/figure/intervention_auto_label.py \
  --out-csv <BC_LABELS.csv> --out-others-csv <BC_OTHERS.csv>

python gpudrive/integrations/il/figure/intervention_paired_rollout.py \
  --csv-path <BC_LABELS.csv> --others-csv <BC_OTHERS.csv> \
  --alpha 0.5 --persistent-k 10 \
  --out-csv <BC_ROLLOUT.csv> --out-summary <BC_SUMMARY.csv>
```

### RL

α = 1, K = 10. The rollout is self-play. The edit is applied only on embedding dimensions the chosen slot already wins in the max pool, and on up to four nearby partners (within 50 m) that win at least one pooled dimension.

```bash
python gpudrive/integrations/rl/figure/intervention_auto_label.py \
  --max-cont-agents 128 --prefer-pool-winner \
  --model-path /YOUR/DATA/DIRECTORY \
  --model-name model_PPO____R_10000__03_26_07_22_28_521_015217.pt \
  --out-csv <RL_LABELS.csv> --out-others-csv <RL_OTHERS.csv>

python gpudrive/integrations/rl/figure/intervention_paired_rollout.py \
  --csv-path <RL_LABELS.csv> --others-csv <RL_OTHERS.csv> \
  --model-path /YOUR/DATA/DIRECTORY \
  --model-name model_PPO____R_10000__03_26_07_22_28_521_015217.pt \
  --max-cont-agents 128 \
  --alpha 1 --persistent-k 10 \
  --pool-survivors --pool-survivor-k 4 --win-dims-only \
  --out-csv <RL_ROLLOUT.csv> --out-summary <RL_SUMMARY.csv>
```

Pass `--out-csv` and `--out-summary` explicitly. The default summary path can overwrite an existing file under `/YOUR/DATA/DIRECTORY`.
