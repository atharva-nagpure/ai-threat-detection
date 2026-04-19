"""
Tests for all adversarial attack implementations.
"""

import pytest
import torch

from src.attacks import FastGradientSignMethod, ProjectedGradientDescent, CarliniWagner, DeepFool


# ── FGSM ────────────────────────────────────────────────────────────────────

class TestFGSM:
    def test_init(self, simple_model):
        attack = FastGradientSignMethod(simple_model, epsilon=0.3)
        assert attack.epsilon == 0.3
        assert attack.model is simple_model

    def test_output_shape(self, simple_model, dummy_batch):
        images, labels = dummy_batch
        attack = FastGradientSignMethod(simple_model, epsilon=0.1)
        adv = attack.generate(images, labels)
        assert adv.shape == images.shape

    def test_output_range(self, simple_model, dummy_batch):
        images, labels = dummy_batch
        attack = FastGradientSignMethod(simple_model, epsilon=0.3)
        adv = attack.generate(images, labels)
        assert adv.min() >= 0.0
        assert adv.max() <= 1.0

    def test_perturbation_bounded(self, simple_model, dummy_batch):
        images, labels = dummy_batch
        eps = 0.1
        attack = FastGradientSignMethod(simple_model, epsilon=eps)
        adv = attack.generate(images, labels)
        diff = (adv - images).abs().max().item()
        assert diff <= eps + 1e-6


# ── PGD ─────────────────────────────────────────────────────────────────────

class TestPGD:
    def test_output_shape(self, simple_model, dummy_batch):
        images, labels = dummy_batch
        attack = ProjectedGradientDescent(simple_model, epsilon=0.1, alpha=0.01, num_iter=5)
        adv = attack.generate(images, labels)
        assert adv.shape == images.shape

    def test_output_range(self, simple_model, dummy_batch):
        images, labels = dummy_batch
        attack = ProjectedGradientDescent(simple_model, epsilon=0.3, alpha=0.01, num_iter=5)
        adv = attack.generate(images, labels)
        assert adv.min() >= 0.0
        assert adv.max() <= 1.0

    def test_perturbation_bounded(self, simple_model, dummy_batch):
        images, labels = dummy_batch
        eps = 0.1
        attack = ProjectedGradientDescent(simple_model, epsilon=eps, alpha=0.01, num_iter=5)
        adv = attack.generate(images, labels)
        linf = (adv - images).abs().max().item()
        assert linf <= eps + 1e-6


# ── C&W ─────────────────────────────────────────────────────────────────────

class TestCW:
    def test_output_shape(self, simple_model, dummy_batch):
        images, labels = dummy_batch
        attack = CarliniWagner(simple_model, max_iterations=10, learning_rate=0.01)
        adv = attack.generate(images, labels)
        assert adv.shape == images.shape

    def test_output_range(self, simple_model, dummy_batch):
        images, labels = dummy_batch
        attack = CarliniWagner(simple_model, max_iterations=10)
        adv = attack.generate(images, labels)
        assert adv.min() >= -0.01  # tanh space may have tiny float rounding
        assert adv.max() <= 1.01


# ── DeepFool ────────────────────────────────────────────────────────────────

class TestDeepFool:
    def test_output_shape(self, simple_model, dummy_batch):
        images, labels = dummy_batch
        attack = DeepFool(simple_model, num_classes=10, max_iter=5)
        adv = attack.generate(images, labels)
        assert adv.shape == images.shape

    def test_output_range(self, simple_model, dummy_batch):
        images, labels = dummy_batch
        attack = DeepFool(simple_model, num_classes=10, max_iter=5)
        adv = attack.generate(images, labels)
        assert adv.min() >= 0.0
        assert adv.max() <= 1.0
