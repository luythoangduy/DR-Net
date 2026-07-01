"""
DR-Net: Momentum-Anchored Multi-Scale Fusion Model for Long-Tailed Chest X-Ray Classification

Implements the architecture described in the manuscript "DR-Net: Mitigating
Gradient-Induced Feature Drift in Long-Tailed Chest X-Ray Classification via
Momentum Anchoring" (Eq. 1-11):

1. Backbone (ResNet50/DenseNet121/EfficientNetV2) extracts feature maps h (Eq. 1)
2. A momentum branch mirrors the final block and is updated only via an EMA
   of the main branch weights, with a stop-gradient applied to its output (Eq. 2-3)
3. A multi-scale fusion module (parallel 1x1/3x3/5x5 convs) captures lesions
   at different spatial scales and is fused with the momentum branch before
   pooling (Eq. 9-10)
4. Global average pooling + MLP classification head (Eq. 11)
"""

from copy import deepcopy

import torch
import torch.nn as nn
import torch.nn.functional as F

from .backbone import get_backbone


class MomentumBranch(nn.Module):
    """
    EMA reference branch for the final block (Eq. 2-3).

    Mirrors ``final_block`` but is never updated by backpropagation: its
    parameters (and buffers) are only ever refreshed via an exponential
    moving average of the main branch, called once per training step.
    """

    def __init__(self, final_block, momentum=0.999):
        super().__init__()
        self.momentum = momentum
        self.ema_block = deepcopy(final_block)
        for param in self.ema_block.parameters():
            param.requires_grad = False

    def forward(self, x):
        # Stop-gradient: the momentum branch never contributes gradients
        # back into the shared backbone features.
        with torch.no_grad():
            return self.ema_block(x)

    @torch.no_grad()
    def update(self, main_block):
        """EMA update: eps_t = m * eps_{t-1} + (1 - m) * theta_{t-1} (Eq. 3)."""
        for p_ema, p_main in zip(self.ema_block.parameters(), main_block.parameters()):
            p_ema.data.mul_(self.momentum).add_(p_main.data, alpha=1.0 - self.momentum)
        for b_ema, b_main in zip(self.ema_block.buffers(), main_block.buffers()):
            if b_ema.dtype.is_floating_point:
                b_ema.data.mul_(self.momentum).add_(b_main.data, alpha=1.0 - self.momentum)
            else:
                # Non-floating buffers (e.g. BatchNorm's num_batches_tracked) are
                # copied directly; EMA is not meaningful for integer counters.
                b_ema.data.copy_(b_main.data)


class MultiScaleFusion(nn.Module):
    """
    Momentum-Anchored Multi-Scale Fusion module (Eq. 9).

    Extracts scale-diverse responses from ``h`` via parallel 1x1/3x3/5x5
    convolutions (each reducing channels to C/reduction), concatenates them,
    and projects back to C channels.
    """

    def __init__(self, channels, reduction=8, use_conv1x1=True, use_conv3x3=True, use_conv5x5=True):
        super().__init__()
        if not (use_conv1x1 or use_conv3x3 or use_conv5x5):
            raise ValueError("MultiScaleFusion requires at least one enabled branch")

        reduced_channels = max(channels // reduction, 1)
        self.use_conv1x1 = use_conv1x1
        self.use_conv3x3 = use_conv3x3
        self.use_conv5x5 = use_conv5x5

        if use_conv1x1:
            self.conv1x1 = nn.Conv2d(channels, reduced_channels, kernel_size=1)
        if use_conv3x3:
            self.conv3x3 = nn.Conv2d(channels, reduced_channels, kernel_size=3, padding=1)
        if use_conv5x5:
            self.conv5x5 = nn.Conv2d(channels, reduced_channels, kernel_size=5, padding=2)

        num_branches = sum([use_conv1x1, use_conv3x3, use_conv5x5])
        self.project = nn.Conv2d(reduced_channels * num_branches, channels, kernel_size=1)

    def forward(self, h):
        branches = []
        if self.use_conv1x1:
            branches.append(self.conv1x1(h))
        if self.use_conv3x3:
            branches.append(self.conv3x3(h))
        if self.use_conv5x5:
            branches.append(self.conv5x5(h))
        return self.project(torch.cat(branches, dim=1))


class ChestXrayModel(nn.Module):
    """
    DR-Net: Momentum-Anchored Multi-Scale Fusion Network for chest X-ray classification.

    Args:
        num_classes: Number of disease classes
        backbone: Backbone architecture name (resnet50, densenet121, efficientnet_v2_s/m/l)
        pretrained: Use pretrained backbone weights
        dropout_rate: Dropout rate in the classification head
        use_momentum: Enable the momentum-anchored reference branch (Eq. 2-3)
        momentum: EMA coefficient m for the momentum branch (default 0.999)
        use_multiscale: Enable the multi-scale fusion module (Eq. 9)
        multiscale_reduction: Channel reduction factor for each fusion branch
        use_conv1x1, use_conv3x3, use_conv5x5: Enable/disable individual
            multi-scale branches (for the kernel-configuration ablation)
    """

    def __init__(self,
                 num_classes=14,
                 backbone='efficientnet_v2_s',
                 pretrained=True,
                 dropout_rate=0.3,
                 use_momentum=True,
                 momentum=0.999,
                 use_multiscale=True,
                 multiscale_reduction=8,
                 use_conv1x1=True,
                 use_conv3x3=True,
                 use_conv5x5=True):
        super().__init__()

        self.num_classes = num_classes
        self.backbone_name = backbone
        self.use_momentum = use_momentum
        self.use_multiscale = use_multiscale

        # Backbone and final block (Eq. 1)
        self.backbone, self.final_block, self.feature_dim = get_backbone(backbone, pretrained)

        # Momentum branch: EMA mirror of the final block (Eq. 2-3)
        if self.use_momentum:
            self.momentum_branch = MomentumBranch(self.final_block, momentum=momentum)
        else:
            self.momentum_branch = None

        # Multi-scale fusion module (Eq. 9)
        if self.use_multiscale:
            self.multiscale_fusion = MultiScaleFusion(
                self.feature_dim,
                reduction=multiscale_reduction,
                use_conv1x1=use_conv1x1,
                use_conv3x3=use_conv3x3,
                use_conv5x5=use_conv5x5,
            )
        else:
            self.multiscale_fusion = None

        # Classification head (Eq. 11)
        self.classifier = nn.Sequential(
            nn.BatchNorm1d(self.feature_dim),
            nn.Linear(self.feature_dim, 512),
            nn.ReLU(),
            nn.Dropout(dropout_rate),
            nn.Linear(512, num_classes)
        )

    def fuse_features(self, x):
        """
        Run the backbone and fuse momentum-anchored / multi-scale features (Eq. 1-10).

        Returns the fused feature map z (before pooling), of shape [B, C, H'', W''].
        """
        backbone_features = self.backbone(x)
        h = self.final_block(backbone_features)

        # Multi-scale spatial fusion (Eq. 9), falls back to h when disabled
        z_att = self.multiscale_fusion(h) if self.use_multiscale else h

        # Momentum-anchored reference stream (Eq. 2), added when enabled
        if self.use_momentum:
            z_ema = self.momentum_branch(backbone_features)
            z = z_att + z_ema
        else:
            z = z_att

        return z

    def forward(self, x):
        """
        Forward pass.

        Args:
            x: Input images [B, 3, H, W]

        Returns:
            logits: Class predictions [B, num_classes]
        """
        z = self.fuse_features(x)

        # Global average pooling (Eq. 11)
        pooled = F.adaptive_avg_pool2d(z, (1, 1)).flatten(1)

        logits = self.classifier(pooled)

        if self.training and self.use_momentum:
            self.momentum_branch.update(self.final_block)

        return logits

    def get_features(self, x):
        """Extract fused, pooled features (useful for Grad-CAM / drift analysis)."""
        z = self.fuse_features(x)
        return F.adaptive_avg_pool2d(z, (1, 1)).flatten(1)

    def freeze_backbone(self):
        """Freeze backbone and final block for fine-tuning."""
        for param in self.backbone.parameters():
            param.requires_grad = False
        for param in self.final_block.parameters():
            param.requires_grad = False

    def unfreeze_backbone(self):
        """Unfreeze backbone and final block."""
        for param in self.backbone.parameters():
            param.requires_grad = True
        for param in self.final_block.parameters():
            param.requires_grad = True


def create_model(config):
    """
    Create a DR-Net model from a configuration dict.

    Args:
        config: Configuration dict with 'backbone', 'momentum', and 'multiscale' keys

    Returns:
        model: ChestXrayModel instance
    """
    backbone_cfg = config['backbone']
    momentum_cfg = config.get('momentum', {})
    multiscale_cfg = config.get('multiscale', {})

    model = ChestXrayModel(
        num_classes=config.get('num_classes', 14),
        backbone=backbone_cfg['name'],
        pretrained=backbone_cfg.get('pretrained', True),
        dropout_rate=config.get('dropout_rate', 0.3),
        use_momentum=momentum_cfg.get('use_momentum', True),
        momentum=momentum_cfg.get('momentum', 0.999),
        use_multiscale=multiscale_cfg.get('use_multiscale', True),
        multiscale_reduction=multiscale_cfg.get('reduction', 8),
        use_conv1x1=multiscale_cfg.get('use_conv1x1', True),
        use_conv3x3=multiscale_cfg.get('use_conv3x3', True),
        use_conv5x5=multiscale_cfg.get('use_conv5x5', True),
    )

    return model


if __name__ == '__main__':
    # Smoke test: matches the component ablation in the paper (Table II)
    print("Testing DR-Net model creation...")

    x = torch.randn(4, 3, 224, 224)

    configs = {
        'baseline (no momentum, no multiscale)': dict(use_momentum=False, use_multiscale=False),
        'multiscale only': dict(use_momentum=False, use_multiscale=True),
        'momentum only': dict(use_momentum=True, use_multiscale=False),
        'full DR-Net': dict(use_momentum=True, use_multiscale=True),
    }

    for name, overrides in configs.items():
        model = ChestXrayModel(num_classes=14, backbone='efficientnet_v2_s', pretrained=False, **overrides)
        model.train()
        out = model(x)
        n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
        print(f"\n=== {name} ===")
        print(f"Output: {out.shape}")
        print(f"Trainable parameters: {n_params:,}")
