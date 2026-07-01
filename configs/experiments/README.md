# Experiment Configuration Files

This directory contains complete YAML configuration files for DR-Net experiments.

## Usage

Run training with any experiment config:

```bash
python train.py --config configs/experiments/drnet_full_effv2s.yaml
```

## Available Experiments

- **`drnet_full_effv2s.yaml`**: DR-Net (paper default) — EfficientNetV2-S with momentum
  anchoring (Eq. 2-3) + multi-scale fusion (Eq. 9), two-stage training. Reproduces the
  main result (mean AUC 0.873).
- **`baseline_effv2s.yaml`**: EfficientNetV2-S with momentum anchoring and multi-scale
  fusion both disabled, two-stage training. Corresponds to the "Baseline" row of the
  component ablation (Table II).
- **`baseline_effv2s_1phase.yaml`**: Same baseline architecture, single-stage training
  on the full dataset (no Stage 1 / Stage 2 split).

To reproduce the other rows of the component ablation (multiscale-only, momentum-only)
or the backbone/momentum-coefficient/kernel sensitivity studies, copy
`drnet_full_effv2s.yaml` and toggle the relevant fields under `momentum:` / `multiscale:`
/ `model.backbone` as described below.

## Config File Structure

Each config file contains:

```yaml
experiment_name: drnet_full_effv2s
description: "Brief description"

# Model configuration
model:
  num_classes: 14
  backbone: efficientnet_v2_s
  pretrained: true
  dropout_rate: 0.3

# Momentum branch (Eq. 2-3)
momentum:
  use_momentum: true
  momentum: 0.999          # EMA coefficient m

# Multi-scale fusion (Eq. 9)
multiscale:
  use_multiscale: true
  reduction: 8              # C -> C/8 per branch
  use_conv1x1: true
  use_conv3x3: true
  use_conv5x5: true

# Data configuration
data:
  data_dir: /kaggle/input/data
  image_size: [224, 224]
  seed: 85
  valid_pct: 0.125

# Stage 1: Abnormal images only
phase1:
  filter_normal: true
  batch_size: 64
  loss: bce
  freeze_epochs: 3
  total_epochs: 20

# Stage 2: All images (omit this block for single-stage training)
phase2:
  filter_normal: false
  batch_size: 128
  loss: asymmetric
  epochs: 5
  lr_min: 0.00002
  lr_max: 0.00008
  load_from_phase1: true

# Evaluation
evaluation:
  batch_size: 128
  save_predictions: true
```

## Key Parameters

### Momentum Branch (`momentum:`)
- **`use_momentum`**: Enable/disable the EMA reference branch on the final block
- **`momentum`**: EMA coefficient `m`. Paper default is `0.999`; the sensitivity
  study (Table `momentum_coefficient`) shows `m=0.90` and `m=0.999` both perform
  well, while `m=0.99` is unstable — treat `m` as needing per-dataset validation.

### Multi-Scale Fusion (`multiscale:`)
- **`use_multiscale`**: Enable/disable the fusion module entirely
- **`reduction`**: Channel reduction factor per branch (default 8, i.e. C/8)
- **`use_conv1x1` / `use_conv3x3` / `use_conv5x5`**: Toggle individual receptive-field
  branches, matching the kernel-configuration ablation (Table `ablation_kernel`).
  The 3x3 branch is the most important; removing 5x5 can sometimes help by dropping
  irrelevant anatomical context.

### Backbone (`model.backbone`)
- **`efficientnet_v2_s`**: Default, best-performing backbone (mean AUC 0.873)
- **`resnet50`**, **`densenet121`**: For the backbone comparison study (Table
  `backbone_comparison`); both peak around mean AUC 0.849.

## Creating New Experiments

Copy an existing config and modify the parameters:

```bash
cp configs/experiments/drnet_full_effv2s.yaml configs/experiments/my_experiment.yaml
# Edit my_experiment.yaml
python train.py --config configs/experiments/my_experiment.yaml
```

## Important Notes

1. **Data Directory**: Update `data.data_dir` to your local path
2. **Batch Size**: Adjust based on your GPU memory (default: Stage 1 bs=64, Stage 2 bs=128)
3. **Single-stage training**: Omit the `phase2:` block to train in a single stage on
   the full dataset (see `baseline_effv2s_1phase.yaml`)
4. **Save Names**: Models are saved with names from `phase1.save_name` and `phase2.save_name`
