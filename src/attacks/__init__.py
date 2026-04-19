"""
Module for adversarial attacks.
"""
from .fgsm import FastGradientSignMethod
from .pgd import ProjectedGradientDescent
from .cw import CarliniWagner
from .deepfool import DeepFool

__all__ = ["FastGradientSignMethod", "ProjectedGradientDescent", "CarliniWagner", "DeepFool"]
