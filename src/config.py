import os

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(PROJECT_ROOT, "data")
METADATA_PATH = os.path.join(PROJECT_ROOT, "dataset_files", "HAM10000_metadata")
FIGURES_DIR = os.path.join(PROJECT_ROOT, "figures")
MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
OUTPUTS_DIR = os.path.join(PROJECT_ROOT, "outputs")

for dir_path in [FIGURES_DIR, MODELS_DIR, OUTPUTS_DIR]:
    os.makedirs(dir_path, exist_ok=True)

IMAGE_SIZE = 224
BATCH_SIZE = 32
NUM_WORKERS = 4

CLASS_NAMES = {
    "akiec": "Actinic Keratoses",
    "bcc": "Basal Cell Carcinoma",
    "bkl": "Benign Keratosis",
    "df": "Dermatofibroma",
    "mel": "Melanoma",
    "nv": "Melanocytic Nevi",
    "vasc": "Vascular Lesions",
}

CLASS_ABBREV = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]

# Training parameters
RANDOM_SEED = 42
TRAIN_RATIO = 0.8
VAL_RATIO = 0.1
TEST_RATIO = 0.1

# Model hyperparameters (will be tuned)
LEARNING_RATES = [1e-4, 1e-3, 1e-2]
EPOCHS_OPTIONS = [10, 20, 30]
WEIGHT_DECAY = 1e-4

# Final training parameters (after tuning)
FINAL_EPOCHS = 25
FINAL_LR = 1e-4
