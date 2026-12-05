"""Tests for data_loader module."""

from unittest.mock import patch

import numpy as np
import pytest

from mnist_classifier import load_data


@pytest.mark.slow
def test_load_data():
    """Test that data loading works correctly (slow test - downloads actual data)."""
    (x_train, y_train), (x_test, y_test) = load_data()

    # Check shapes
    assert x_train.shape == (60000, 28, 28)
    assert y_train.shape == (60000,)
    assert x_test.shape == (10000, 28, 28)
    assert y_test.shape == (10000,)

    # Check data types (normalization creates float64)
    assert x_train.dtype == "float64"
    assert y_train.dtype == "uint8"


@patch("tensorflow.keras.datasets.mnist.load_data")
def test_load_data_mock(mock_load_data):
    """Test data loading with mocked data (fast test)."""
    # Mock the MNIST data
    mock_load_data.return_value = (
        (
            np.random.rand(60000, 28, 28).astype("float32"),
            np.random.randint(0, 10, 60000).astype("int32"),
        ),
        (
            np.random.rand(10000, 28, 28).astype("float32"),
            np.random.randint(0, 10, 10000).astype("int32"),
        ),
    )

    (x_train, y_train), (x_test, y_test) = load_data()

    # Check shapes
    assert x_train.shape == (60000, 28, 28)
    assert y_train.shape == (60000,)
    assert x_test.shape == (10000, 28, 28)
    assert y_test.shape == (10000,)

    # Check data types
    assert x_train.dtype == "float32"
    assert y_train.dtype == "int32"

    # Verify mock was called
    mock_load_data.assert_called_once()
