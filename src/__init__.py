"""
AI Adversarial — Framework for adversarial machine learning research.

Provides modular implementations of state-of-the-art adversarial attacks,
defense mechanisms, and robustness evaluation tools for deep learning models.
"""

__version__ = "0.1.0"

from .attacks import FastGradientSignMethod, ProjectedGradientDescent, CarliniWagner, DeepFool
from .defenses import AdversarialTrainer, InputSanitizer
from .evaluation import RobustnessEvaluator
from .models import load_standard_classifier
from .utils import plot_adversarial_example, get_mnist_loaders, get_cifar10_loaders

__all__ = [
    "FastGradientSignMethod",
    "ProjectedGradientDescent",
    "CarliniWagner",
    "DeepFool",
    "AdversarialTrainer",
    "InputSanitizer",
    "RobustnessEvaluator",
    "load_standard_classifier",
    "plot_adversarial_example",
    "get_mnist_loaders",
    "get_cifar10_loaders",
]
