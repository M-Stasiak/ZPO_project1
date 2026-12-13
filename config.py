from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "data" / "wool_pipes_dataset"
PLOTS_DIR = PROJECT_DIR / "plots"


ACCELERATOR = "gpu"  # "cpu", "auto"
BATCH_SIZE = 32
EPOCHS = 200
LEARNING_RATE = 1e-5
RANDOM_SEED = 42

VAL_SIZE = 0.2
CLASS_WEIGHTS = [1.0, 9.0]
IMAGE_SIZE = 256

MEAN = [0.485, 0.456, 0.406]
STD = [0.229, 0.224, 0.225]