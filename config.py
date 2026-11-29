from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
DATASET_DIR = PROJECT_DIR / "data" / "wool_pipes_dataset"

# Training configuration
ACCELERATOR = "gpu"  # "cpu", "auto"
BATCH_SIZE = 32
EPOCHS = 200
LEARNING_RATE = 1e-3
RANDOM_SEED = 42

# Dataset configuration
VAL_SIZE = 0.2