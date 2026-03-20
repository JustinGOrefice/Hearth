"""Tests for model module."""

import pytest
import tensorflow as tf
from mnist_classifier import create_model


def test_create_model():
    """Test that model creation works correctly."""
    model = create_model()
    
    # Check model type
    assert isinstance(model, tf.keras.Model)
    
    # Check input shape
    assert model.input_shape == (None, 28, 28)
    
    # Check output shape
    assert model.output_shape == (None, 10)
    
    # Check that model can make predictions
    dummy_input = tf.random.normal((1, 28, 28))
    output = model(dummy_input)
    assert output.shape == (1, 10)


@pytest.mark.integration
def test_model_training():
    """Test model training with sample data (integration test)."""
    model = create_model()
    
    # Create sample data
    x_train = tf.random.normal((100, 28, 28))
    y_train = tf.random.uniform((100,), maxval=10, dtype=tf.int32)
    
    # Compile model
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    
    # Test training for one epoch
    history = model.fit(x_train, y_train, epochs=1, verbose=0)
    
    # Check that training completed
    assert 'loss' in history.history
    assert 'accuracy' in history.history
