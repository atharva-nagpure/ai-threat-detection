"""
Module for adversarial defenses.
"""
from .adversarial_training import AdversarialTrainer
from .preprocessing import InputSanitizer

__all__ = ["AdversarialTrainer", "InputSanitizer"]
