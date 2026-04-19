"""
Tests for adversarial defense mechanisms.
"""

import torch

from src.defenses.preprocessing import InputSanitizer


class TestInputSanitizer:
    def test_gaussian_smooth_shape(self):
        images = torch.rand(2, 3, 32, 32)
        result = InputSanitizer.gaussian_smooth(images, kernel_size=3, sigma=1.0)
        assert result.shape == images.shape

    def test_gaussian_smooth_range(self):
        images = torch.rand(2, 1, 28, 28)
        result = InputSanitizer.gaussian_smooth(images)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_bit_depth_reduce_quantises(self):
        images = torch.rand(2, 1, 8, 8)
        result = InputSanitizer.bit_depth_reduce(images, bits=2)
        # With 2 bits there are only 4 possible values: 0, 1/3, 2/3, 1
        unique = torch.unique(result)
        assert len(unique) <= 4

    def test_bit_depth_reduce_range(self):
        images = torch.rand(4, 3, 16, 16)
        result = InputSanitizer.bit_depth_reduce(images, bits=4)
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_spatial_smooth_shape(self):
        images = torch.rand(2, 1, 28, 28)
        result = InputSanitizer.spatial_smooth(images, kernel_size=3)
        assert result.shape == images.shape

    def test_apply_default_pipeline(self):
        images = torch.rand(2, 1, 28, 28)
        result = InputSanitizer.apply(images)
        assert result.shape == images.shape
        assert result.min() >= 0.0
        assert result.max() <= 1.0

    def test_apply_custom_methods(self):
        images = torch.rand(2, 3, 32, 32)
        result = InputSanitizer.apply(images, methods=["gaussian_smooth"])
        assert result.shape == images.shape

    def test_apply_unknown_method_raises(self):
        images = torch.rand(2, 1, 8, 8)
        try:
            InputSanitizer.apply(images, methods=["nonexistent"])
            assert False, "Should have raised ValueError"
        except ValueError:
            pass


class TestAdversarialTrainer:
    def test_train_epoch_returns_metrics(self, simple_model, device):
        from torch.utils.data import DataLoader, TensorDataset
        from src.attacks import FastGradientSignMethod
        from src.defenses import AdversarialTrainer

        images = torch.rand(16, 1, 28, 28)
        labels = torch.randint(0, 10, (16,))
        loader = DataLoader(TensorDataset(images, labels), batch_size=8)

        attack = FastGradientSignMethod(simple_model, epsilon=0.1)
        optimizer = torch.optim.SGD(simple_model.parameters(), lr=0.01)
        trainer = AdversarialTrainer(simple_model, attack, loader, optimizer)

        metrics = trainer.train_epoch()
        assert "epoch_loss" in metrics
        assert "adversarial_accuracy" in metrics
        assert isinstance(metrics["epoch_loss"], float)
