# MNIST Digit Classifier

A TensorFlow-based neural network for classifying handwritten digits from the MNIST dataset.

## Project Structure

```
mnist-classifier/
├── src/
│   └── mnist_classifier/
│       ├── __init__.py          # Package initialization
│       ├── cli.py               # Command-line interface
│       ├── data_loader.py       # Data loading and preprocessing
│       ├── model.py             # Model architecture
│       └── py.typed             # Type hints support
├── tests/                       # Test suite
├── pyproject.toml              # Project configuration
├── README.md                    # This file
└── .gitignore                   # Git ignore patterns
```

## Setup

1. Install uv (if not already installed):
    ```bash
    curl -LsSf https://astral.sh/uv/install.sh | sh
    source ~/.local/bin/env
    ```

2. Install the package in development mode:
    ```bash
    uv sync --dev
    ```

3. Run training via CLI:
    ```bash
    mnist-train
    ```

3. Or use as a Python package:
    ```python
    from mnist_classifier import load_data, create_model
    
    (x_train, y_train), (x_test, y_test) = load_data()
    model = create_model()
    model.fit(x_train, y_train, epochs=5)
    model.evaluate(x_test, y_test, verbose=2)
    ```

## Development

Install development dependencies:
```bash
uv sync --dev
```

Run linting:
```bash
uv run ruff check .
```

Run tests:
```bash
uv run pytest
```

Run tests with coverage:
```bash
uv run pytest --cov=src/mnist_classifier --cov-report=term-missing
```

Run specific test file:
```bash
uv run pytest tests/test_model.py
```

Run tests excluding slow tests:
```bash
uv run pytest -m "not slow"
```