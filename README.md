# DR-Net: Momentum-Anchored Multi-Scale Fusion for Long-Tailed Chest X-Ray Classification

Official PyTorch / FastAI implementation of

> **DR-Net: Mitigating Gradient-Induced Feature Drift in Long-Tailed Chest X-Ray Classification via Momentum Anchoring**
> Hoang Khuong Duy, Nguyen Huu Duy, Huynh Cong Viet Ngu*
> FPT University, Vietnam (*corresponding author: nguhcv@fe.edu.vn)

---

## Abstract

Automated chest X-ray (CXR) classification in real-world settings is hindered by two
coupled factors: the long-tailed distribution of thoracic diseases and the pronounced
morphological heterogeneity of lesions. In deep convolutional networks, this imbalance
can induce a *feature drift* effect, whereby high-capacity layers are disproportionately
influenced by gradients from frequent classes, weakening the representation of rare but
clinically critical conditions. We address this problem with *Drift-Resist Net* (DR-Net),
which combines temporal representation stability with spatial adaptability. DR-Net
introduces a selective momentum update strategy for the final block, forming a slowly
evolving reference branch that acts as a temporal low-pass filter to anchor semantic
features against high-frequency gradient noise while allowing rapid adaptation in earlier
layers. In parallel, a calibrated multi-scale fusion module captures lesions at diverse
spatial scales while limiting the influence of irrelevant anatomical context from overly
large receptive fields. Experiments on the ChestX-ray14 dataset show that DR-Net achieves
strong and consistent performance across 14 thoracic pathologies, with notable
improvements on rare classes such as Hernia (AUC 0.953) and Pneumothorax (AUC 0.926).
Further feature-drift and gradient-alignment analyses indicate that momentum anchoring
stabilizes class-level representations and reduces rare-class gradient conflict. These
results suggest that decoupling feature stability from instantaneous gradient updates is
a promising direction for robust long-tailed CXR classification.

**Keywords:** Deep Learning, Chest X-ray Classification, Long-Tailed Distribution, Momentum Anchoring, Feature Drift, Multi-Scale Fusion

---

## Overview

<p align="center">
  <img src="assets/figures/overview_fetc_expand.png" width="800" alt="DR-Net architecture overview">
</p>

The input image $x$ is encoded by an EfficientNetV2-S backbone ($g_\theta \circ f$) to
produce feature maps $h$. A parallel momentum branch ($g_\epsilon$) generates temporally
stable embeddings $z_{\mathrm{ema}}$. A stop-gradient operation is applied to
$z_{\mathrm{ema}}$, preventing back-propagation updates to $g_\epsilon$ — instead,
$g_\epsilon$ is updated exclusively via the exponential moving average (EMA) of the main
encoder's weights, making it resistant to noisy gradients. These anchored features are
then fused with multi-scale spatial representations ($1{\times}1$, $3{\times}3$,
$5{\times}5$) via element-wise addition before global average pooling (GAP) and
classification.

<p align="center">
  <img src="assets/figures/variational_disease_localization.png" width="480" alt="Disease localization variability in CXR images">
</p>

Real-world CXR cohorts combine a long-tailed disease distribution with extreme spatial
and morphological heterogeneity of lesions — from subtle nodules to diffuse infiltrations
and large consolidations — which biases standard training toward frequent, spatially
consistent pathologies.

### Momentum Path (Eq. 1-3)

```
h      = g_theta(f(x))                          # main branch, final block g_theta
z_ema  = g_epsilon(f(x))                         # momentum branch, stop-gradient
eps_t  = m * eps_{t-1} + (1 - m) * theta_{t-1}   # EMA update, m = 0.999 by default
```

The momentum branch mirrors only the **final semantic block** of the backbone. It is
initialized from the main encoder ($\epsilon_0 = \theta_0$) and thereafter updated
exclusively through the EMA recursion above — never through gradient descent. Because
EMA implicitly integrates a geometrically decayed history of past gradients (see Section
3.3.1 of the paper), it acts as a temporal low-pass filter that damps the high-frequency,
majority-class-driven fluctuations that would otherwise erode rare-class structure.
Naively sharing an optimizer or simply reducing the reference branch's learning rate
(Table `ref_optimizer` below) does **not** reproduce this effect, since it only rescales
gradient magnitude, not direction.

### Momentum-Anchored Multi-Scale Fusion (Eq. 9-11)

```
z_att = W'_1x1 * Concat(W_1x1 * h, W_3x3 * h, W_5x5 * h)   # each branch: C -> C/8
z     = z_att + z_ema                                       # fusion, before pooling
z_hat = GlobalAvgPool(z)                                    # Eq. 11
logits = Classifier(z_hat)                                  # BN -> Linear(512) -> ReLU -> Dropout(0.3) -> Linear(K)
```

Three parallel convolutions ($1{\times}1$, $3{\times}3$, $5{\times}5$), each reducing
channels to $C/8$, extract scale-diverse responses from the main branch. They are
concatenated and projected back to $C$ channels, then added to the momentum-anchored
stream **before** pooling, so multi-scale and temporally stabilized patterns interact at
every spatial location.

---

## Results

### Comparison with Existing Methods (ChestX-ray14, AUC)

| Pathology | Wang et al. | DualCheXNet | SynthEnsemble | Wang'21 | ImageGCN | Swin-CheX | Duy'25 | **Ours** |
|---|---|---|---|---|---|---|---|---|
| Atelectasis | 0.700 | 0.809 | 0.834 | 0.779 | 0.802 | 0.781 | 0.831 | **0.846** |
| Cardiomegaly | 0.810 | 0.925 | 0.920 | 0.895 | 0.894 | 0.875 | 0.927 | **0.941** |
| Effusion | 0.759 | 0.864 | 0.890 | 0.836 | 0.874 | 0.824 | 0.898 | **0.904** |
| Infiltration | 0.661 | 0.735 | 0.741 | 0.710 | 0.709 | 0.701 | 0.747 | **0.753** |
| Mass | 0.693 | 0.868 | 0.873 | 0.834 | 0.843 | 0.822 | 0.877 | **0.888** |
| Nodule | 0.669 | 0.780 | 0.806 | 0.777 | 0.768 | 0.780 | 0.800 | **0.822** |
| Pneumonia | 0.658 | 0.768 | 0.776 | 0.737 | 0.715 | 0.713 | 0.791 | **0.800** |
| Pneumothorax | 0.799 | 0.889 | 0.902 | 0.878 | 0.900 | 0.871 | 0.918 | **0.926** |
| Consolidation | 0.703 | 0.790 | 0.816 | 0.759 | 0.796 | 0.748 | 0.832 | **0.834** |
| Edema | 0.805 | 0.888 | 0.910 | 0.855 | 0.883 | 0.848 | 0.915 | **0.926** |
| Emphysema | 0.833 | 0.937 | 0.929 | 0.933 | 0.915 | 0.914 | 0.938 | **0.940** |
| Fibrosis | 0.786 | 0.805 | 0.833 | 0.838 | 0.825 | 0.826 | 0.840 | **0.851** |
| Pleural Thickening | 0.684 | 0.806 | 0.813 | 0.791 | 0.791 | 0.778 | 0.817 | **0.833** |
| Hernia | 0.872 | 0.916 | 0.917 | 0.938 | 0.943 | 0.855 | 0.953 | **0.953** |
| **Mean AUC** | 0.745 | 0.841 | 0.854 | 0.826 | 0.832 | 0.810 | 0.863 | **0.873** |

DR-Net attains a mean AUC of **0.873**, exceeding the previous best (SynthEnsemble,
0.854) by 1.9 points, with the largest gains on rare and spatially heterogeneous
pathologies: Hernia (0.953), Pneumothorax (0.926), and Edema (0.926).

### Component Ablation (Table II)

| Multi-Scale Fusion | Momentum (m=0.999) | Mean AUC | GFLOPs | Parameters |
|:---:|:---:|:---:|:---:|:---:|
| ✗ | ✗ | 0.8547 | 2.901G | 20.843M |
| ✓ | ✗ | 0.8615 | 3.253G | 28.012M |
| ✗ | ✓ | 0.8687 | 2.918G | 21.173M |
| ✓ | ✓ | **0.8725** | 3.629G | 28.342M |

Momentum anchoring alone contributes more (+1.40 pts) than multi-scale fusion alone
(+0.68 pts), and combining them adds a further 0.38-1.10 pts rather than saturating —
the two components address largely orthogonal failure modes (temporal drift vs. spatial
scale mismatch). Reproduce this table with the `momentum:`/`multiscale:` toggles in
`configs/experiments/drnet_full_effv2s.yaml` (see [Configuration](#configuration)).

### Multi-Scale Kernel Configuration

| Conv1x1 | Conv3x3 | Conv5x5 | Mean AUC |
|:---:|:---:|:---:|:---:|
| ✓ | ✓ | ✓ | 0.8725 |
| ✗ | ✓ | ✓ | 0.8673 |
| ✓ | ✗ | ✓ | 0.8647 |
| ✓ | ✓ | ✗ | 0.8830 |
| ✗ | ✗ | ✗ | 0.8655 |

The default DR-Net configuration (all three branches) is used for the main comparison
above. Removing the $3{\times}3$ branch causes the largest drop (0.8647), showing
mid-level spatial context is essential. Removing $5{\times}5$ slightly *improves* AUC
(0.8830) in this experiment, suggesting its large receptive field sometimes mixes
pathological signal with uninformative anatomical structures (rib shadows, clavicle
overlaps) — see Section 4.3 of the paper for discussion.

### Backbone Comparison

| Backbone | Mean AUC |
|---|:---:|
| DenseNet121 | 0.8490 |
| ResNet50 | 0.8491 |
| **EfficientNetV2-S** | **0.8725** |

### Momentum Sensitivity

| Anchored Blocks | Mean AUC | | Momentum $m$ | Mean AUC |
|---|:---:|---|---|:---:|
| [1] (final block only) | **0.8725** | | 0.90 | 0.8732 |
| [1, 2] | 0.8622 | | 0.99 | 0.8497 |
| [1, 2, 3] | 0.8677 | | 0.999 | **0.8725** |

Anchoring only the final block is best — earlier layers need to adapt quickly to
low-level, class-agnostic statistics, while the final block carries the class-
discriminative semantics most exposed to majority-class bias. $m=0.90$ and $m=0.999$
both work well; $m=0.99$ is unstable, so treat it as needing per-dataset validation.

### Reference Branch Optimization Strategy

| Setting | Slower Rate | Mean AUC |
|---|:---:|:---:|
| Shared optimizer (default) | N/A | 0.8694 |
| SGD | 0.1x | 0.8563 |
| Adam | 0.1x | 0.8581 |
| AdamW | 0.1x | 0.8586 |
| **Momentum (EMA)** | N/A | **0.8725** |

Simply decoupling the reference branch with a reduced learning rate *degrades*
performance — it rescales gradient magnitude, not direction. Only the EMA update, which
aggregates a history of past updates, produces a stabilizing effect.

<p align="center">
  <img src="assets/figures/Different_momentum.png" width="800" alt="Comparison of optimization strategies for the reference branch">
</p>

### Feature Drift and Gradient-Alignment Analysis

<p align="center">
  <img src="assets/figures/drift.png" width="47%" alt="Class prototype drift">
  <img src="assets/figures/frad_vs.png" width="47%" alt="Rare-gradient alignment">
</p>

During Stage 2 training, the baseline exhibits substantially larger class-prototype
displacement than DR-Net, especially for rare classes: average rare-class drift reaches
0.0438 for the baseline vs. 0.0065 for DR-Net (0.0377 vs. 0.0054 for common classes).
Momentum anchoring also reduces rare-class gradient conflict — the fraction of negative
cosine alignment between the full-batch and rare-class-only gradients drops from 16.4% to
7.9%, with a less severe worst case (-0.429 vs. -0.291).

### Qualitative (Grad-CAM)

<p align="center">
  <img src="assets/figures/Fetc_expand_gradcam.png" width="800" alt="Grad-CAM visualizations">
</p>

Grad-CAM computed from the fused feature map $z$ shows the model attending to clinically
meaningful regions: the enlarged cardiac silhouette for Cardiomegaly, the pleural line
for Pneumothorax, and diffuse lobar-boundary patterns for texture-like pathologies such as
Atelectasis and Infiltration.

---

## Project Structure

```
DR-Net/
├── configs/
│   ├── config.py                # Python config API (backbones, component presets)
│   └── experiments/              # YAML experiment configs
│       ├── drnet_full_effv2s.yaml    # Paper default (momentum + multi-scale)
│       ├── baseline_effv2s.yaml      # No momentum, no multi-scale, two-stage
│       ├── baseline_effv2s_1phase.yaml
│       └── README.md
│
├── models/
│   ├── backbone.py               # ResNet50, DenseNet121, EfficientNetV2-S/M/L
│   └── model.py                  # DR-Net: MomentumBranch, MultiScaleFusion, ChestXrayModel
│
├── data/
│   └── fastai_data.py            # FastAI DataBlock for ChestX-ray14
│
├── training/
│   ├── fastai_learner.py         # FastAI Learner construction
│   └── losses.py                 # BCE, Focal, Asymmetric losses
│
├── assets/figures/                # Figures reproduced from the manuscript
├── train.py                       # Main training script (two-stage, YAML-driven)
├── evaluate_fastai.py             # Evaluation script
├── TRAINING_GUIDE.md              # Detailed training guide
└── README.md                      # This file
```

---

## Installation

```bash
pip install -r requirements.txt
```

**Dependencies:** PyTorch + torchvision, FastAI, scikit-learn, pandas, numpy, PyYAML

---

## Quick Start

```bash
# Train DR-Net (paper default: EfficientNetV2-S + momentum anchoring + multi-scale fusion)
python train.py --config configs/experiments/drnet_full_effv2s.yaml

# Train the baseline for comparison
python train.py --config configs/experiments/baseline_effv2s.yaml
```

⚠️ **Before training**: update `data.data_dir` in the YAML config to your ChestX-ray14
data path.

### Evaluation

```bash
python evaluate_fastai.py --model_path models/phase2_model --data_dir /path/to/data
```

**Output:** per-class ROC-AUC scores (14 disease categories) and the mean ROC-AUC.

### Programmatic Usage

```python
from models.model import ChestXrayModel

# Full DR-Net
model = ChestXrayModel(
    num_classes=14,
    backbone='efficientnet_v2_s',
    use_momentum=True,
    momentum=0.999,
    use_multiscale=True,
)

# Baseline (no momentum, no multi-scale fusion)
baseline = ChestXrayModel(
    num_classes=14,
    backbone='efficientnet_v2_s',
    use_momentum=False,
    use_multiscale=False,
)
```

---

## Configuration

Every experiment is a self-contained YAML file under `configs/experiments/`. The two
components introduced by the paper are configured independently:

```yaml
momentum:
  use_momentum: true
  momentum: 0.999          # EMA coefficient m

multiscale:
  use_multiscale: true
  reduction: 8              # C -> C/8 per branch
  use_conv1x1: true
  use_conv3x3: true
  use_conv5x5: true
```

See [`configs/experiments/README.md`](configs/experiments/README.md) and
[`TRAINING_GUIDE.md`](TRAINING_GUIDE.md) for the full schema and how to reproduce every
ablation table above.

---

## Dataset

Experiments use [ChestX-ray14](https://nihcc.app.box.com/v/ChestXray-NIHCC)
(112,120 frontal-view radiographs, 14 thoracic disease labels). Images are resized to
$224 \times 224$ and normalized with ImageNet statistics. The patient-level 70/10/20
train/validation/test split follows the label handling and split construction protocol
used by SynthEnsemble (Ashraf et al., 2023).

---

## Citation

Coming soon.

---

## License

This project is for **research purposes only**.

---

## Acknowledgments

- ChestX-ray14 dataset: Wang et al., 2017
- FastAI framework: Howard & Gugger, 2020
- Two-stage training protocol and data split follow SynthEnsemble (Ashraf et al., 2023)
