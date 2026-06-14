#!/usr/bin/env python3
"""Download CIFAR-10 dataset."""

from adversarial_visualizer.config.defaults import DATA_DIR
from adversarial_visualizer.data.datasets import load_cifar10


def main() -> None:
    print(f"Downloading CIFAR-10 to {DATA_DIR}...")
    load_cifar10(download=True)
    print("Done.")


if __name__ == "__main__":
    main()
