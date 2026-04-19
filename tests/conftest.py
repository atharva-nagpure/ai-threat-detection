"""
Shared pytest fixtures for the test suite.
"""

import pytest
import torch
import torch.nn as nn


class SimpleCNN(nn.Module):
    """Tiny CNN for fast unit testing — NOT for real evaluation."""

    def __init__(self, in_channels: int = 1, num_classes: int = 10):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 8, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d(4),
        )
        self.classifier = nn.Linear(8 * 4 * 4, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = x.view(x.size(0), -1)
        return self.classifier(x)


@pytest.fixture
def device():
    """Return the best available device."""
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


@pytest.fixture
def simple_model(device):
    """Return a small CNN on the test device."""
    model = SimpleCNN(in_channels=1, num_classes=10).to(device)
    model.eval()
    return model


@pytest.fixture
def dummy_batch(device):
    """Return a (images, labels) tuple for a batch of 4 greyscale 28x28 images."""
    images = torch.rand(4, 1, 28, 28, device=device)
    labels = torch.randint(0, 10, (4,), device=device)
    return images, labels
