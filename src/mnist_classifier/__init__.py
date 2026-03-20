"""
MNIST Digit Classifier Package

A TensorFlow-based neural network for classifying handwritten digits.
"""

__version__ = "0.1.0"
__author__ = "Justin GOrefice"

from .data_loader import load_data
from .model import create_model

__all__ = ["load_data", "create_model"]
