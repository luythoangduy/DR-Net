# Training Guide

This guide explains how to train DR-Net using the YAML configuration system.

## Quick Start

```bash
# Train DR-Net (paper default): momentum anchoring + multi-scale fusion
python train.py --config configs/experiments/drnet_full_effv2s.yaml

# Train the baseline (no momentum, no multi-scale) for comparison
python train.py --config configs/experiments/baseline_effv2s.yaml

# Train the baseline in a single stage on the full dataset
python train.py --config configs/experiments/baseline_effv2s_1phase.yaml
```

## Training Workflow

The training script implements the two-stage protocol from the paper (Section IV):

### Stage 1: Learn from Abnormal Images
- **Data**: Only abnormal images (`filter_normal: true`)
- **Batch size**: 64
- **Loss**: Binary Cross-Entropy (BCE)
- **Training**:
  - Freeze backbone for 3 epochs
  - Fine-tune for 20 epochs total
  - Use the LR range test (Smith, 2017) to pick the base learning rate

### Stage 2: Fine-tune with All Images
- **Data**: All images including normal (`filter_normal: false`)
- **Batch size**: 128
- **Loss**: Asymmetric Loss (ASL)
- **Training**:
  - Load weights from Stage 1
  - Unfreeze all layers
  - `fit_one_cycle` for 5 epochs with `lr_range=(2e-5, 8e-5)`

Throughout both stages, the momentum branch (if enabled) is updated automatically
after every training batch, inside the model's `forward()` call — no extra callback
or scheduling is required. The EMA coefficient `m` (default `0.999`) is fixed for
the whole run, matching the paper: "the momentum coefficient is set to m=0.999
unless otherwise stated."

To train in a single stage instead, omit the `phase2:` block from your config
(see `baseline_effv2s_1phase.yaml`).

## Available Experiments

```bash
# DR-Net (paper default): EfficientNetV2-S + momentum + multi-scale
python train.py --config configs/experiments/drnet_full_effv2s.yaml

# Baseline: EfficientNetV2-S, no momentum, no multi-scale
python train.py --config configs/experiments/baseline_effv2s.yaml

# Baseline, single-stage training
python train.py --config configs/experiments/baseline_effv2s_1phase.yaml
```

See `configs/experiments/README.md` for how to derive the other rows of the
paper's ablation tables (multiscale-only, momentum-only, backbone comparison,
momentum-coefficient sensitivity, kernel-configuration ablation) by copying
`drnet_full_effv2s.yaml` and toggling `momentum:` / `multiscale:` / `model.backbone`.

## Customizing Experiments

### Create a New Config File

1. Copy an existing config:
```bash
cp configs/experiments/drnet_full_effv2s.yaml configs/experiments/my_experiment.yaml
```

2. Edit the config file:
```yaml
experiment_name: my_experiment
description: "My custom experiment"

model:
  backbone: efficientnet_v2_s  # or resnet50, densenet121

momentum:
  use_momentum: true
  momentum: 0.999  # try 0.90, 0.99, 0.999

multiscale:
  use_multiscale: true
  use_conv1x1: true
  use_conv3x3: true
  use_conv5x5: true  # try false to drop the large receptive field
```

3. Run training:
```bash
python train.py --config configs/experiments/my_experiment.yaml
```

### Key Parameters to Experiment With

| Parameter | Options | Notes |
|-----------|---------|-------|
| `model.backbone` | `efficientnet_v2_s`, `resnet50`, `densenet121` | EfficientNetV2-S is best in the paper (0.873 vs ~0.849) |
| `momentum.use_momentum` | true, false | Toggles the EMA reference branch |
| `momentum.momentum` | 0.90, 0.99, 0.999 | 0.90 and 0.999 both perform well; 0.99 is unstable |
| `multiscale.use_multiscale` | true, false | Toggles the fusion module |
| `multiscale.use_conv1x1/3x3/5x5` | true, false | Kernel-configuration ablation |
| `phase1.batch_size` | 32, 64 | Adjust based on GPU memory |
| `phase2.batch_size` | 64, 128 | Adjust based on GPU memory |

## Output Files

After training, you'll get:

1. **Stage 1 model**: saved under `phase1.save_name` (in the FastAI models directory)
2. **Stage 2 model**: saved under `phase2.save_name` (final model)
3. **Predictions**: `{experiment_name}_predictions.pt` (test set predictions)

## Evaluation Metrics

The script automatically evaluates on the held-out test set and reports:
- **Mean ROC-AUC**: Average across all 14 disease classes
- **Per-class ROC-AUC**: Individual scores for each disease

```
ROC AUC Labels:
  Atelectasis        : 0.8460
  Cardiomegaly       : 0.9410
  ...

Mean AUC Score: 0.8725
```

## Tips for Good Results

1. **Use the LR range test in Stage 1**: Set `phase1.use_lr_finder: true`
2. **Monitor validation loss**: Training includes early stopping
3. **Start with the default config**: Use `drnet_full_effv2s.yaml` as the baseline to compare against
4. **Adjust batch sizes for your GPU**:
   - 8GB VRAM: EfficientNetV2-S with bs=32/64
   - 16GB VRAM: EfficientNetV2-S with bs=64/128

## Troubleshooting

### Out of Memory Error
Reduce batch sizes in config:
```yaml
phase1:
  batch_size: 32  # reduce from 64
phase2:
  batch_size: 64  # reduce from 128
```

### Data Directory Not Found
Update data path in config:
```yaml
data:
  data_dir: /path/to/your/data  # update this
```

### Poor Performance
Check:
1. Using pretrained weights (`model.pretrained: true`)
2. Sufficient training epochs (20 for Stage 1, 5 for Stage 2)
3. Momentum coefficient is `0.999` (or `0.90`) rather than `0.99`, which is unstable
4. Data augmentation is enabled (built into the FastAI DataBlock)

## Next Steps

1. Train baseline: `python train.py --config configs/experiments/baseline_effv2s.yaml`
2. Train DR-Net: `python train.py --config configs/experiments/drnet_full_effv2s.yaml`
3. Compare results
4. Try different backbones or momentum/multi-scale toggles
5. Run ablation studies to understand the contribution of each component
