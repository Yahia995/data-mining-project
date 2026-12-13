"""Project-wide configuration constants (DT-51)."""

# Transformer preprocessing rule: dialectal Arabic fine-tuning performs better
# without lemmatization/stemming (empirical finding on Darija / Algerian dialect).
USE_LEMMATIZATION = False

# Random seed for reproducibility across all experiments.
RANDOM_SEED = 42

# Default fine-tuning hyperparameters.
TRANSFORMER_MAX_LENGTH = 128
TRANSFORMER_EPOCHS = 5
TRANSFORMER_BATCH_SIZE = 16
TRANSFORMER_LEARNING_RATES = (2e-5, 3e-5, 5e-5)
TRANSFORMER_FOCAL_GAMMA = 2.0
TRANSFORMER_LABEL_SMOOTHING = 0.1

# Checkpoint directories.
DZIRIBERT_BEST_DIR = "models/dziribert_best"
MARBERTV2_BEST_DIR = "models/marbertv2_best"
ARABERTV2_BEST_DIR = "models/arabertv2_best"
TRANSFORMER_STACKING_META_PATH = "models/transformer_stacking_meta.pkl"
