"""
FastAI Learner creation for DR-Net (momentum-anchored, multi-scale fusion model)
"""

from fastai.vision.all import *
import torch.nn as nn

from .losses import FocalLoss, AsymmetricLoss


# Loss Wrapper for FastAI
class ChestXrayLoss(Module):
    def __init__(self, loss_type, **kwargs):
        super().__init__()
        if loss_type == 'focal':
            self.loss = FocalLoss(
                alpha=kwargs.get('focal_alpha', 1),
                gamma=kwargs.get('focal_gamma', 2)
            )
        elif loss_type == 'asymmetric':
            self.loss = AsymmetricLoss(
                gamma_neg=kwargs.get('asymmetric_gamma_neg', 4),
                gamma_pos=kwargs.get('asymmetric_gamma_pos', 1)
            )
        elif loss_type == 'bce':
            self.loss = nn.BCEWithLogitsLoss()
        else:
            raise ValueError(f"Unsupported loss type: {loss_type}")

    def forward(self, preds, targets):
        return self.loss(preds, targets)


# Model Wrapper for FastAI
class ModelWrapper(nn.Module):
    """Wrapper to ensure model works with FastAI"""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, x):
        return self.model(x)


def create_fastai_learner(
    dls,                            # DataLoaders object
    model=None,                     # Pre-instantiated model
    num_classes=14,                 # Number of output classes
    dropout_rate=0.3,               # Dropout rate for classifier
    mixup=False,                    # Whether to use mixup augmentation
    wd=1e-2,                        # Weight decay
    cbs=None,                       # Additional callbacks
    loss_type='bce',                # Loss type: 'bce', 'focal', or 'asymmetric'
    focal_alpha=1,                  # Focal loss alpha parameter
    focal_gamma=2,                  # Focal loss gamma parameter
    asymmetric_gamma_neg=4,         # Asymmetric loss gamma for negative samples
    asymmetric_gamma_pos=1,         # Asymmetric loss gamma for positive samples
    use_momentum=True,              # Enable the momentum-anchored branch (Eq. 2-3)
    momentum=0.999,                 # EMA coefficient for the momentum branch
    use_multiscale=True,            # Enable the multi-scale fusion module (Eq. 9)
    multiscale_reduction=8,         # Channel reduction factor per fusion branch
    use_conv1x1=True,               # Enable the 1x1 fusion branch
    use_conv3x3=True,               # Enable the 3x3 fusion branch
    use_conv5x5=True,               # Enable the 5x5 fusion branch
    model_name='efficientnet_v2_s', # Backbone architecture
    use_fp16=True                   # Use mixed precision training
):
    """
    Create a FastAI Learner for the DR-Net ChestXrayModel.

    The momentum branch is updated automatically inside the model's forward
    pass during training, so no dedicated callback is required.

    Returns:
        learn: FastAI Learner
    """
    # Import model here to avoid circular import
    from models.model import ChestXrayModel

    # Create model if not provided
    if model is None:
        model = ChestXrayModel(
            num_classes=num_classes,
            backbone=model_name,
            dropout_rate=dropout_rate,
            use_momentum=use_momentum,
            momentum=momentum,
            use_multiscale=use_multiscale,
            multiscale_reduction=multiscale_reduction,
            use_conv1x1=use_conv1x1,
            use_conv3x3=use_conv3x3,
            use_conv5x5=use_conv5x5,
        )
        print(f"\nCreated model: {model_name}")
        print(f"  Momentum branch: {use_momentum} (m={momentum})")
        print(f"  Multi-scale fusion: {use_multiscale} (1x1={use_conv1x1}, 3x3={use_conv3x3}, 5x5={use_conv5x5})")

    # Prepare default callbacks
    default_cbs = [
        SaveModelCallback(monitor='valid_loss'),  # Save best model
        EarlyStoppingCallback(monitor='valid_loss', patience=3)  # Early stopping
    ]

    # Add user-specified callbacks
    if cbs is not None:
        if isinstance(cbs, list):
            default_cbs.extend(cbs)
        else:
            default_cbs.append(cbs)

    # Create the learner with custom model and loss
    learn = Learner(
        dls,
        model,
        loss_func=ChestXrayLoss(
            loss_type=loss_type,
            focal_alpha=focal_alpha,
            focal_gamma=focal_gamma,
            asymmetric_gamma_neg=asymmetric_gamma_neg,
            asymmetric_gamma_pos=asymmetric_gamma_pos
        ),
        metrics=[accuracy_multi, F1ScoreMulti(), RocAucMulti()],  # Multi-label metrics
        wd=wd,
        cbs=default_cbs
    )

    # Wrap the model for FastAI compatibility
    learn.model = ModelWrapper(learn.model)

    # Enable mixed precision training if requested
    if use_fp16:
        learn.to_fp16()

    # Add mixup if requested (suitable for multi-label with BCE)
    if mixup:
        learn.add_cb(MixUp())

    # Add progress bar and CSV logger (only works in interactive/notebook environment)
    try:
        get_ipython().__class__.__name__
        # Running in IPython/Jupyter
        learn.add_cb(ProgressCallback())
        learn.add_cb(CSVLogger())
    except NameError:
        # Not in notebook - skip ProgressCallback to avoid display errors
        pass

    print(f"\nLearner created successfully!")
    print(f"  Loss: {loss_type}")
    print(f"  Weight decay: {wd}")
    print(f"  Mixed precision: {use_fp16}")
    print(f"  Metrics: accuracy_multi, F1ScoreMulti, RocAucMulti")

    return learn


if __name__ == '__main__':
    from data.fastai_data import prepare_chestxray14_dataframe, create_dataloaders

    # Test learner creation
    print("Testing learner creation...")

    data_dir = '/kaggle/input/data'
    train_val_df, disease_labels, _ = prepare_chestxray14_dataframe(data_dir, seed=85, filter_normal=True)
    dls = create_dataloaders(train_val_df, disease_labels, batch_size=64)

    # Create learner
    learn = create_fastai_learner(
        dls,
        num_classes=14,
        loss_type='bce',
        model_name='efficientnet_v2_s'
    )

    print("\nLearner created successfully!")
    print(f"Model: {learn.model}")
