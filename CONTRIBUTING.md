# Contributing to AI Adversarial

Thank you for considering contributing to this project! Here's how you can help.

## Getting Started

1. **Fork** the repository
2. **Clone** your fork locally
3. **Create a branch** for your feature or fix:
   ```bash
   git checkout -b feature/your-feature-name
   ```
4. **Install** in development mode:
   ```bash
   pip install -e ".[dev]"
   ```

## Development Workflow

### Code Style

- Follow [PEP 8](https://pep8.org/) conventions
- Use meaningful variable and function names
- Add docstrings to all public classes and functions
- Format code with `black`:
  ```bash
  black src/ tests/
  ```

### Running Tests

```bash
pytest tests/ -v
```

Make sure all tests pass before submitting a pull request.

### Adding a New Attack

1. Create a new file in `src/attacks/` (e.g., `src/attacks/my_attack.py`)
2. Implement a class with a `generate(images, labels)` method that returns adversarial images
3. Export it in `src/attacks/__init__.py`
4. Add tests in `tests/test_attacks.py`
5. Update the README feature table

### Adding a New Defense

1. Create or extend a file in `src/defenses/`
2. Follow the existing pattern for the `apply()` method interface
3. Add tests in `tests/test_defenses.py`

## Pull Requests

1. Ensure your code passes `pytest` and `flake8`
2. Write clear, descriptive commit messages
3. Reference any related issues in the PR description
4. Keep PRs focused — one feature or fix per PR

## Reporting Issues

- Use the GitHub issue tracker
- Include steps to reproduce any bugs
- Specify your Python version, OS, and PyTorch version

## License

By contributing, you agree that your contributions will be licensed under the same [AGPL-3.0 License](LICENSE) that covers this project.
