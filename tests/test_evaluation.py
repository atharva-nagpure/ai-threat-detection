"""
Tests for the robustness evaluation pipeline.
"""

import torch
from torch.utils.data import DataLoader, TensorDataset

from src.attacks import FastGradientSignMethod
from src.evaluation import RobustnessEvaluator


class TestRobustnessEvaluator:
    def test_evaluate_returns_expected_keys(self, simple_model, device):
        images = torch.rand(16, 1, 28, 28)
        labels = torch.randint(0, 10, (16,))
        loader = DataLoader(TensorDataset(images, labels), batch_size=8)

        attack = FastGradientSignMethod(simple_model, epsilon=0.3)
        evaluator = RobustnessEvaluator(simple_model, loader, device=device)
        results = evaluator.evaluate(attack, max_batches=2)

        expected_keys = {"total_samples", "original_accuracy", "attack_success_rate", "average_l2_distortion"}
        assert set(results.keys()) == expected_keys

    def test_evaluate_values_are_valid(self, simple_model, device):
        images = torch.rand(8, 1, 28, 28)
        labels = torch.randint(0, 10, (8,))
        loader = DataLoader(TensorDataset(images, labels), batch_size=8)

        attack = FastGradientSignMethod(simple_model, epsilon=0.1)
        evaluator = RobustnessEvaluator(simple_model, loader, device=device)
        results = evaluator.evaluate(attack, max_batches=1)

        assert 0. <= results["original_accuracy"] <= 1.
        assert 0. <= results["attack_success_rate"] <= 1.
        assert results["average_l2_distortion"] >= 0.
        assert results["total_samples"] == 8
