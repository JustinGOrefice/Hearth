"""Pytest configuration and fixtures."""

import importlib.util

import pytest

# The MNIST example needs TensorFlow, which is optional: `uv sync --extra mnist`.
HAS_TENSORFLOW = importlib.util.find_spec("tensorflow") is not None
collect_ignore = (
    [] if HAS_TENSORFLOW else ["test_model.py", "test_data_loader.py", "test_cli.py"]
)


@pytest.fixture(autouse=True)
def no_python_probe(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep agent tests from starting bash to find out which Python it has."""
    monkeypatch.setattr("hearth.agent.bash_pythons", lambda: None)


@pytest.fixture
def sample_data():
    """Create sample MNIST-like data for testing."""
    import tensorflow as tf

    x = tf.random.normal((100, 28, 28))
    y = tf.random.uniform((100,), maxval=10, dtype=tf.int32)
    return x, y
