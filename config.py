"""
Next Word Prediction - Configuration
====================================
Configuration file for training and prediction hyperparameters
"""

# ============================================================
# DEVICE CONFIGURATION
# ============================================================
# Options: 'cpu', 'cuda', 'auto'
# 'auto' will use GPU if available, otherwise CPU
DEVICE = 'auto'  # Default: CPU (change to 'cuda' or 'auto' for GPU)

# ============================================================
# DATA CONFIGURATION
# ============================================================
# Single file or multiple files
DATA_FILES = ['data_in_1.txt', 'data_in_2.txt']  # List of data files to train on
# Example: ['data_in_1.txt', 'data_in_2.txt', 'data_in_3.txt']

SEQUENCE_LENGTH = 10  # Number of words to use as context for prediction

# ============================================================
# RESUME TRAINING CONFIGURATION
# ============================================================
RESUME_TRAINING = True      # True: Continue from existing model, False: Train from scratch
RESUME_EPOCHS = 50           # Additional epochs to train when resuming
VOCAB_MODE = 'extend'       # Options:
                             #   'keep' - Keep original vocabulary (new words become <UNK>)
                             #   'extend' - Add new words to vocabulary (requires model adjustment)
                             #   'rebuild' - Rebuild vocabulary from all data (recommended)

# ============================================================
# MODEL CONFIGURATION
# ============================================================
EMBEDDING_DIM = 128      # Size of word embeddings
HIDDEN_DIM = 256         # Size of LSTM hidden state
NUM_LAYERS = 2           # Number of LSTM layers
DROPOUT = 0.3            # Dropout rate (0.0 to 1.0)

# ============================================================
# TRAINING CONFIGURATION
# ============================================================
BATCH_SIZE = 64          # Number of sequences per batch
EPOCHS = 50              # Number of training epochs
LEARNING_RATE = 0.001    # Learning rate for optimizer
VALIDATION_SPLIT = 0.1   # Fraction of data for validation (0.1 = 10%)

# ============================================================
# SAVE/LOAD CONFIGURATION
# ============================================================
MODEL_SAVE_PATH = 'next_word_model.pth'
VOCAB_SAVE_PATH = 'vocabulary.pkl'

# ============================================================
# PREDICTION CONFIGURATION
# ============================================================
MAX_PREDICTIONS = 5      # Number of top predictions to show
TEMPERATURE = 1.0        # Sampling temperature (higher = more random)
