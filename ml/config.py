"""Central configuration for the FD001 predictive-maintenance module."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MODELS_DIR = Path(__file__).resolve().parent / "models"
RESULTS_DIR = Path(__file__).resolve().parent / "results"

TRAIN_CSV = DATA_DIR / "FD001_train_clean.csv"
TEST_CSV = DATA_DIR / "FD001_test_clean.csv"

# 18 input features (op3 is constant in FD001 but kept; scaler outputs 0 for it)
FEATURE_COLS = [
    "op1", "op2", "op3",
    "sensor_2", "sensor_3", "sensor_4", "sensor_6",
    "sensor_7", "sensor_8", "sensor_9", "sensor_11",
    "sensor_12", "sensor_13", "sensor_14", "sensor_15",
    "sensor_17", "sensor_20", "sensor_21",
]
TARGET = "RUL_clipped"

# GRU hyperparameters
WINDOW_SIZE = 30
HIDDEN1 = 64
HIDDEN2 = 32
DROPOUT = 0.2
EPOCHS = 150
BATCH_SIZE = 256
LR = 1e-3
PATIENCE = 15
