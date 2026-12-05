"""Command-line interface for MNIST classifier training."""

import argparse
from typing import cast

from . import create_model, load_data


def main() -> None:
    """Main CLI entry point."""
    parser = argparse.ArgumentParser(description="Train MNIST digit classifier")
    parser.add_argument(
        "--epochs", type=int, default=5, help="Number of training epochs"
    )
    parser.add_argument(
        "--batch-size", type=int, default=32, help="Batch size for training"
    )

    args = parser.parse_args()

    print("Loading MNIST data...")
    (x_train, y_train), (x_test, y_test) = load_data()

    print("Creating model...")
    model = create_model()

    print(f"Training for {args.epochs} epochs...")
    model.fit(x_train, y_train, epochs=args.epochs, batch_size=args.batch_size)

    print("Evaluating model...")
    evaluation = cast(list[float], model.evaluate(x_test, y_test, verbose=2))
    accuracy = evaluation[1]
    print(f"Test accuracy: {accuracy:.4f}")


if __name__ == "__main__":
    main()
