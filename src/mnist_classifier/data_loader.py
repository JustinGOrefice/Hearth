import tensorflow as tf
from numpy.typing import NDArray


def load_data() -> tuple[tuple[NDArray, NDArray], tuple[NDArray, NDArray]]:
    (x_train, y_train), (x_test, y_test) = tf.keras.datasets.mnist.load_data()
    x_train, x_test = x_train / 255.0, x_test / 255.0
    return (x_train, y_train), (x_test, y_test)
