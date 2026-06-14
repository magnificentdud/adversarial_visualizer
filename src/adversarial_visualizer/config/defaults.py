"""Configuration constants."""

from pathlib import Path

DEFAULT_EPSILONS = [0.0, 0.005, 0.01, 0.02, 0.03, 0.05, 0.1, 0.2, 0.3]

CIFAR10_MEAN = (0.4914, 0.4822, 0.4465)
CIFAR10_STD = (0.2470, 0.2435, 0.2616)

OUTPUT_DIR = Path("outputs")
FIGURES_DIR = OUTPUT_DIR / "figures"
EXPERIMENTS_DIR = OUTPUT_DIR / "experiments"
DATA_DIR = Path("data")

SUPPORTED_MODELS = ("resnet18", "vgg16")
SUPPORTED_ATTACKS = ("fgsm", "pgd")
SUPPORTED_THEMES = ("dark", "neon", "minimal")

WEBAPP_EPSILON_MIN = 0.0
WEBAPP_EPSILON_MAX = 0.3
WEBAPP_EPSILON_STEP = 0.005
WEBAPP_DEFAULT_EPSILON = 0.03

CIFAR10_CLASS_NAMES = (
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
)

# Optional community CIFAR-10 ResNet18 weights (documented for users)
CIFAR10_RESNET18_WEIGHTS_URL = (
    "https://github.com/huyvnphan/PyTorch_CIFAR10/releases/download/v1.0/resnet18.pt"
)
