"""
Configuration for the Adversarial ML Attacker framework.
"""

import torch

# Global configs
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
DEFAULT_EPSILON = 0.1
DEFAULT_DATA_DIR = "./data"
