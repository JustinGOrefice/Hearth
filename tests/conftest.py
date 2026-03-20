"""Pytest configuration and fixtures."""

import pytest
import tensorflow as tf


@pytest.fixture
def sample_data():
    """Create sample MNIST-like data for testing."""
    x = tf.random.normal((100, 28, 28))
    y = tf.random.uniform((100,), maxval=10, dtype=tf.int32)
    return x, y
