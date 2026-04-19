"""
Pre-trained target classifiers for adversarial robustness evaluation.

Provides a unified loader for common torchvision architectures so that
attack / defense experiments can easily swap the victim model.
"""

import torchvision.models as models


_REGISTRY = {
    "resnet18": lambda w: models.resnet18(weights=models.ResNet18_Weights.DEFAULT if w else None),
    "resnet34": lambda w: models.resnet34(weights=models.ResNet34_Weights.DEFAULT if w else None),
    "resnet50": lambda w: models.resnet50(weights=models.ResNet50_Weights.DEFAULT if w else None),
    "vgg16": lambda w: models.vgg16(weights=models.VGG16_Weights.DEFAULT if w else None),
    "densenet121": lambda w: models.densenet121(weights=models.DenseNet121_Weights.DEFAULT if w else None),
    "mobilenet_v2": lambda w: models.mobilenet_v2(weights=models.MobileNet_V2_Weights.DEFAULT if w else None),
}

SUPPORTED_MODELS = list(_REGISTRY.keys())


def load_standard_classifier(name: str = "resnet18", pretrained: bool = True):
    """
    Load a standard ImageNet classifier from torchvision.

    Args:
        name: Architecture name. One of: resnet18, resnet34, resnet50,
              vgg16, densenet121, mobilenet_v2.
        pretrained: If True, load ImageNet-pretrained weights.

    Returns:
        A ``torch.nn.Module`` in eval mode.

    Raises:
        ValueError: If the requested architecture is not supported.
    """
    if name not in _REGISTRY:
        raise ValueError(
            f"Model '{name}' is not supported. "
            f"Choose from: {', '.join(SUPPORTED_MODELS)}"
        )
    model = _REGISTRY[name](pretrained)
    model.eval()
    return model
