"""
Configuration file for DR-Net: Momentum-Anchored Multi-Scale Fusion Model
for Long-Tailed Chest X-Ray Classification
"""

# Random seed for reproducibility
SEED = 85

# Dataset paths
DATA_DIR = '/kaggle/input/data'
TRAIN_VAL_LIST = 'train_val_list.txt'
TEST_LIST = 'test_list.txt'
DATA_ENTRY = 'Data_Entry_2017.csv'

# Image settings
IMAGE_SIZE = (224, 224)
BATCH_SIZE_PHASE1 = 64  # Phase 1: abnormal images only
BATCH_SIZE_PHASE2 = 128  # Phase 2: full dataset

# Training settings
EPOCHS_FREEZE = 3
EPOCHS_TOTAL = 20
WEIGHT_DECAY = 1e-2
DROPOUT_RATE = 0.3

# Disease labels
DISEASE_LABELS = [
    'Atelectasis', 'Consolidation', 'Infiltration', 'Pneumothorax',
    'Edema', 'Emphysema', 'Fibrosis', 'Effusion', 'Pneumonia',
    'Pleural_Thickening', 'Cardiomegaly', 'Nodule', 'Mass', 'Hernia'
]
NUM_CLASSES = len(DISEASE_LABELS)

# Data split ratios
TRAIN_VAL_RATIO = 0.8  # 80% train, 20% val from train_val set
VAL_PCT = 0.125  # 12.5% validation from training set (1 - 0.875 = 0.125)

# ============== Model Backbone Configurations ==============
BACKBONE_CONFIGS = {
    'resnet50': {
        'name': 'resnet50',
        'pretrained': True,
        'feature_dim': 2048,
        'description': 'ResNet-50 backbone'
    },
    'densenet121': {
        'name': 'densenet121',
        'pretrained': True,
        'feature_dim': 1024,
        'description': 'DenseNet-121 backbone'
    },
    'efficientnet_v2_s': {
        'name': 'efficientnet_v2_s',
        'pretrained': True,
        'feature_dim': 1280,
        'description': 'EfficientNetV2-S backbone (default, best in paper)'
    },
    'efficientnet_v2_m': {
        'name': 'efficientnet_v2_m',
        'pretrained': True,
        'feature_dim': 1280,
        'description': 'EfficientNetV2-M backbone'
    },
    'efficientnet_v2_l': {
        'name': 'efficientnet_v2_l',
        'pretrained': True,
        'feature_dim': 1280,
        'description': 'EfficientNetV2-L backbone'
    }
}

# Default backbone
DEFAULT_BACKBONE = 'efficientnet_v2_s'

# ============== Momentum Branch Configurations (Eq. 2-3) ==============
MOMENTUM_CONFIGS = {
    # Momentum-anchored reference branch enabled/disabled
    'use_momentum': True,

    # EMA coefficient m. Paper default is 0.999; m=0.90 gives a slightly
    # higher peak AUC in the sensitivity study, m=0.99 is unstable.
    'momentum': 0.999,
}

# ============== Multi-Scale Fusion Configurations (Eq. 9) ==============
MULTISCALE_CONFIGS = {
    # Multi-scale fusion module enabled/disabled
    'use_multiscale': True,

    # Channel reduction factor for each parallel branch (C -> C/reduction)
    'reduction': 8,

    # Individual branch toggles (for the kernel-configuration ablation)
    'use_conv1x1': True,
    'use_conv3x3': True,
    'use_conv5x5': True,
}

# Preset component configurations, mirroring the ablation in Table II of the paper
COMPONENT_PRESETS = {
    'baseline': {
        'momentum': {'use_momentum': False, 'momentum': 0.999},
        'multiscale': {'use_multiscale': False, 'reduction': 8,
                        'use_conv1x1': True, 'use_conv3x3': True, 'use_conv5x5': True},
        'description': 'Backbone + classifier only, no momentum anchoring or multi-scale fusion',
    },
    'multiscale_only': {
        'momentum': {'use_momentum': False, 'momentum': 0.999},
        'multiscale': {'use_multiscale': True, 'reduction': 8,
                        'use_conv1x1': True, 'use_conv3x3': True, 'use_conv5x5': True},
        'description': 'Baseline + multi-scale fusion module, no momentum branch',
    },
    'momentum_only': {
        'momentum': {'use_momentum': True, 'momentum': 0.999},
        'multiscale': {'use_multiscale': False, 'reduction': 8,
                        'use_conv1x1': True, 'use_conv3x3': True, 'use_conv5x5': True},
        'description': 'Baseline + momentum-anchored branch, no multi-scale fusion',
    },
    'full': {
        'momentum': {'use_momentum': True, 'momentum': 0.999},
        'multiscale': {'use_multiscale': True, 'reduction': 8,
                        'use_conv1x1': True, 'use_conv3x3': True, 'use_conv5x5': True},
        'description': 'DR-Net: momentum anchoring + multi-scale fusion (paper default)',
    },
}

# ============== Loss Function Configurations ==============
LOSS_CONFIGS = {
    'bce': {
        'name': 'bce',
        'description': 'Binary Cross Entropy Loss'
    },
    'focal': {
        'name': 'focal',
        'alpha': 1,
        'gamma': 2,
        'description': 'Focal Loss for class imbalance'
    },
    'asymmetric': {
        'name': 'asymmetric',
        'gamma_neg': 4,
        'gamma_pos': 1,
        'clip': 0.05,
        'description': 'Asymmetric Loss (ASL)'
    }
}

# Training phase configurations (Section IV.E in the paper)
PHASE1_CONFIG = {
    'loss': 'bce',
    'batch_size': 64,
    'epochs': 3,
    'data_filter': 'abnormal_only',  # Only abnormal images
    'description': 'Stage 1: Train on abnormal images with BCE loss'
}

PHASE2_CONFIG = {
    'loss': 'asymmetric',
    'batch_size': 128,
    'epochs': 5,
    'data_filter': 'all',  # All images including normal
    'lr_range': (2e-5, 8e-5),
    'description': 'Stage 2: Fine-tune on full dataset with ASL'
}

# ============== Experiment Configurations ==============
# Easy configuration for running different experiments
EXPERIMENT_CONFIGS = {
    'baseline_effv2s': {
        'backbone': 'efficientnet_v2_s',
        'component_preset': 'baseline',
        'loss_phase1': 'bce',
        'loss_phase2': 'asymmetric',
        'description': 'Baseline EfficientNetV2-S, no momentum anchoring or multi-scale fusion',
    },
    'multiscale_only_effv2s': {
        'backbone': 'efficientnet_v2_s',
        'component_preset': 'multiscale_only',
        'loss_phase1': 'bce',
        'loss_phase2': 'asymmetric',
        'description': 'EfficientNetV2-S + multi-scale fusion only',
    },
    'momentum_only_effv2s': {
        'backbone': 'efficientnet_v2_s',
        'component_preset': 'momentum_only',
        'loss_phase1': 'bce',
        'loss_phase2': 'asymmetric',
        'description': 'EfficientNetV2-S + momentum anchoring only',
    },
    'drnet_full_effv2s': {
        'backbone': 'efficientnet_v2_s',
        'component_preset': 'full',
        'loss_phase1': 'bce',
        'loss_phase2': 'asymmetric',
        'description': 'DR-Net (paper default): EfficientNetV2-S + momentum anchoring + multi-scale fusion',
    },
    'drnet_full_resnet50': {
        'backbone': 'resnet50',
        'component_preset': 'full',
        'loss_phase1': 'bce',
        'loss_phase2': 'asymmetric',
        'description': 'DR-Net with ResNet50 backbone',
    },
    'drnet_full_densenet121': {
        'backbone': 'densenet121',
        'component_preset': 'full',
        'loss_phase1': 'bce',
        'loss_phase2': 'asymmetric',
        'description': 'DR-Net with DenseNet121 backbone',
    },
}

# ============== Utility Functions ==============
def get_backbone_config(backbone_name=None):
    """Get backbone configuration"""
    if backbone_name is None:
        backbone_name = DEFAULT_BACKBONE
    return BACKBONE_CONFIGS.get(backbone_name, BACKBONE_CONFIGS[DEFAULT_BACKBONE])

def get_component_config(preset_name='full', **overrides):
    """Get momentum/multi-scale component configuration with optional overrides"""
    preset = COMPONENT_PRESETS.get(preset_name, COMPONENT_PRESETS['full'])
    momentum_cfg = {**preset['momentum'], **overrides.get('momentum', {})}
    multiscale_cfg = {**preset['multiscale'], **overrides.get('multiscale', {})}
    return {'momentum': momentum_cfg, 'multiscale': multiscale_cfg}

def get_experiment_config(experiment_name):
    """Get complete experiment configuration"""
    if experiment_name not in EXPERIMENT_CONFIGS:
        raise ValueError(f"Unknown experiment: {experiment_name}. Available: {list(EXPERIMENT_CONFIGS.keys())}")

    exp_config = EXPERIMENT_CONFIGS[experiment_name]

    # Build complete configuration
    backbone_cfg = get_backbone_config(exp_config['backbone'])
    component_cfg = get_component_config(
        exp_config['component_preset'],
        **exp_config.get('component_override', {})
    )

    return {
        'backbone': backbone_cfg,
        'momentum': component_cfg['momentum'],
        'multiscale': component_cfg['multiscale'],
        'loss_phase1': exp_config['loss_phase1'],
        'loss_phase2': exp_config['loss_phase2'],
        'description': exp_config['description']
    }

def print_config(config_dict, indent=0):
    """Pretty print configuration"""
    for key, value in config_dict.items():
        if isinstance(value, dict):
            print("  " * indent + f"{key}:")
            print_config(value, indent + 1)
        else:
            print("  " * indent + f"{key}: {value}")
