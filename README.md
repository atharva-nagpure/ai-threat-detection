# AI Adversarial

[![Python 3.9+](https://img.shields.io/badge/python-3.9%2B-blue.svg)](https://www.python.org/downloads/)
[![License: AGPL v3](https://img.shields.io/badge/License-AGPL%20v3-blue.svg)](https://www.gnu.org/licenses/agpl-3.0)
[![Tests](https://github.com/atharva-nagpure/ai-threat-detection/actions/workflows/ci.yml/badge.svg)](https://github.com/atharva-nagpure/ai-threat-detection/actions)

An industry-ready framework for generating adversarial examples to evaluate machine learning model robustness. This project provides clean, modular implementations of state-of-the-art adversarial attacks, defense mechanisms, and comprehensive robustness evaluation pipelines.

---

## Overview

Deep neural networks are vulnerable to **adversarial examples** — carefully crafted inputs with imperceptible perturbations that cause models to misclassify with high confidence. This framework enables researchers and security engineers to:

- **Generate** adversarial examples using multiple attack algorithms
- **Defend** models using input preprocessing and adversarial training
- **Evaluate** model robustness with standardised metrics

## Architecture

```
┌──────────────────────────────────────────────────────────────┐
│                      AI Adversarial                          │
├────────────────┬──────────────────┬──────────────────────────┤
│    Attacks     │    Defenses      │      Evaluation          │
│                │                  │                          │
│  ▪ FGSM        │  ▪ Adversarial   │  ▪ Attack Success Rate   │
│  ▪ PGD         │    Training      │  ▪ L2 Distortion         │
│  ▪ C&W         │  ▪ Input         │  ▪ Clean Accuracy        │
│  ▪ DeepFool    │    Sanitisation  │  ▪ Batch Evaluation      │
├────────────────┴──────────────────┴──────────────────────────┤
│                   Utilities                                  │
│   ▪ Data Loaders (MNIST, CIFAR-10)   ▪ Visualisation         │
│   ▪ Model Registry (6 architectures) ▪ Configuration         │
└──────────────────────────────────────────────────────────────┘
```

## Features

### Adversarial Attacks

| Attack | Method | Norm | Paper |
|--------|--------|------|-------|
| **FGSM** | Fast Gradient Sign Method | L∞ | [Goodfellow et al., 2015](https://arxiv.org/abs/1412.6572) |
| **PGD** | Projected Gradient Descent | L∞ | [Madry et al., 2018](https://arxiv.org/abs/1706.06083) |
| **C&W** | Carlini & Wagner | L2 | [Carlini & Wagner, 2017](https://arxiv.org/abs/1608.04644) |
| **DeepFool** | Minimal perturbation | L2 | [Moosavi-Dezfooli et al., 2016](https://arxiv.org/abs/1511.04599) |

### Defenses

- **Adversarial Training** — Mixed-objective training with configurable clean/adversarial loss ratio
- **Input Sanitisation** — JPEG compression, Gaussian smoothing, bit-depth reduction, and median filtering

### Evaluation

- **Attack Success Rate (ASR)** — Percentage of correctly classified inputs that become misclassified
- **L2 Distortion** — Average perturbation magnitude for successful attacks
- **Batch evaluation** with configurable sample limits

### Model Support

Pre-configured loaders for 6 ImageNet architectures: ResNet-18, ResNet-34, ResNet-50, VGG-16, DenseNet-121, and MobileNetV2.

---

## Installation

> **Prerequisites:** Python ≥ 3.9, pip

```bash
# Clone the repository
git clone https://github.com/atharva-nagpure/ai-threat-detection.git
cd ai-threat-detection

# Create & activate a virtual environment
python -m venv venv
.\venv\Scripts\activate      # Windows
source venv/bin/activate     # macOS / Linux

# Install the package in editable mode
pip install -e .

# (Optional) Install dev dependencies
pip install -e ".[dev]"
```

## Quick Start

### 1. Run an FGSM Attack

```python
import torch
from src.attacks import FastGradientSignMethod
from src.models import load_standard_classifier

# Load a pretrained ResNet-18
model = load_standard_classifier("resnet18", pretrained=True)
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = model.to(device)

# Create the attack
attack = FastGradientSignMethod(model, epsilon=0.03)

# Generate adversarial examples (images must be [0, 1] range)
adv_images = attack.generate(images, labels)
```

### 2. Evaluate Robustness

```python
from src.evaluation import RobustnessEvaluator
from src.utils import get_cifar10_loaders

_, test_loader = get_cifar10_loaders(batch_size=32)
evaluator = RobustnessEvaluator(model, test_loader)

results = evaluator.evaluate(attack, max_batches=10)
print(f"Clean Accuracy:      {results['original_accuracy']:.2%}")
print(f"Attack Success Rate: {results['attack_success_rate']:.2%}")
print(f"Avg L2 Distortion:   {results['average_l2_distortion']:.4f}")
```

### 3. Defend with Input Sanitisation

```python
from src.defenses import InputSanitizer

# Apply a pipeline of defenses
sanitised = InputSanitizer.apply(
    adv_images,
    methods=["bit_depth_reduce", "gaussian_smooth"]
)
```

### 4. Adversarial Training

```python
from src.attacks import ProjectedGradientDescent
from src.defenses import AdversarialTrainer
from src.utils import get_mnist_loaders

train_loader, _ = get_mnist_loaders(batch_size=64)
attack = ProjectedGradientDescent(model, epsilon=0.3, alpha=0.01, num_iter=7)
optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

trainer = AdversarialTrainer(model, attack, train_loader, optimizer, adv_ratio=0.5)

for epoch in range(10):
    metrics = trainer.train_epoch()
    print(f"Epoch {epoch+1} | Loss: {metrics['epoch_loss']:.4f} | Adv Acc: {metrics['adversarial_accuracy']:.2%}")
```

### Jupyter Notebooks

Interactive demonstrations are available in the [`notebooks/`](notebooks/) directory:

| Notebook | Description |
|----------|-------------|
| [01-fgsm-demonstration.ipynb](notebooks/01-fgsm-demonstration.ipynb) | End-to-end FGSM attack on ImageNet ResNet-18 |

---

## Project Structure

```
ai-threat-detection/
├── src/
│   ├── __init__.py              # Public API exports
│   ├── config.py                # Global configuration
│   ├── attacks/
│   │   ├── __init__.py
│   │   ├── fgsm.py              # Fast Gradient Sign Method
│   │   ├── pgd.py               # Projected Gradient Descent
│   │   ├── cw.py                # Carlini & Wagner
│   │   └── deepfool.py          # DeepFool
│   ├── defenses/
│   │   ├── __init__.py
│   │   ├── adversarial_training.py
│   │   └── preprocessing.py     # Input sanitisation defenses
│   ├── evaluation/
│   │   ├── __init__.py
│   │   └── metrics.py           # Robustness evaluator
│   ├── models/
│   │   ├── __init__.py
│   │   └── target_models.py     # Pre-trained model loader
│   └── utils/
│       ├── __init__.py
│       ├── data_loader.py       # MNIST & CIFAR-10 loaders
│       └── visualization.py     # Adversarial example plotting
├── tests/
│   ├── conftest.py              # Shared fixtures
│   ├── test_attacks.py
│   ├── test_defenses.py
│   └── test_evaluation.py
├── notebooks/
│   └── 01-fgsm-demonstration.ipynb
├── .github/
│   └── workflows/
│       └── ci.yml               # GitHub Actions CI
├── pyproject.toml
├── LICENSE                      # AGPL-3.0
├── README.md
├── CONTRIBUTING.md
└── .gitignore
```

---

## Running Tests

```bash
pytest tests/ -v
```

## Contributing

Contributions are welcome! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines.

## License

This project is licensed under the **GNU Affero General Public License v3.0** — see the [LICENSE](LICENSE) file for details.

## Author

**Atharva Nagpure** — [@atharva-nagpure](https://github.com/atharva-nagpure)

---

## References

- Goodfellow, I. J., Shlens, J., & Szegedy, C. (2015). *Explaining and Harnessing Adversarial Examples*. [arXiv:1412.6572](https://arxiv.org/abs/1412.6572)
- Madry, A., Makelov, A., Schmidt, L., Tsipras, D., & Vladu, A. (2018). *Towards Deep Learning Models Resistant to Adversarial Attacks*. [arXiv:1706.06083](https://arxiv.org/abs/1706.06083)
- Carlini, N. & Wagner, D. (2017). *Towards Evaluating the Robustness of Neural Networks*. [arXiv:1608.04644](https://arxiv.org/abs/1608.04644)
- Moosavi-Dezfooli, S.-M., Fawzi, A., & Frossard, P. (2016). *DeepFool: a Simple and Accurate Tool to Fool Deep Neural Networks*. [arXiv:1511.04599](https://arxiv.org/abs/1511.04599)
