# Resume Training & Multi-File Guide

This guide explains how to continue training your model and add new data files.

## Table of Contents
- [Quick Start](#quick-start)
- [Resume Training](#resume-training)
- [Adding New Data Files](#adding-new-data-files)
- [Vocabulary Modes](#vocabulary-modes)
- [Configuration Options](#configuration-options)
- [Examples](#examples)

## Quick Start

### Training from Scratch
```python
# In config.py
DATA_FILES = ['data_in.txt']
RESUME_TRAINING = False
EPOCHS = 50
```

### Resuming Training
```python
# In config.py
DATA_FILES = ['data_in.txt']  # Same files
RESUME_TRAINING = True
RESUME_EPOCHS = 30  # Train 30 more epochs
VOCAB_MODE = 'keep'  # Keep existing vocabulary
```

### Adding New Data
```python
# In config.py
DATA_FILES = ['data_in.txt', 'new_data.txt', 'more_data.txt']
RESUME_TRAINING = True
RESUME_EPOCHS = 30
VOCAB_MODE = 'extend'  # Add new words from new files
```

## Resume Training

### When to Resume
- You want to train for more epochs
- Your training was interrupted
- You want to fine-tune the model
- You want to add new training data

### How it Works
1. Loads the saved model from `next_word_model.pth`
2. Loads the vocabulary from `vocabulary.pkl`
3. Restores the optimizer state (learning rate, momentum, etc.)
4. Continues from the last epoch
5. Preserves loss history for accurate plotting

### Files Required
- `next_word_model.pth` - Model weights, config, optimizer state, losses
- `vocabulary.pkl` - Word-to-index mappings

## Adding New Data Files

### Multiple Files
You can train on multiple text files at once:

```python
DATA_FILES = [
    'book1.txt',
    'book2.txt',
    'articles.txt',
    'more_text.txt'
]
```

### File Format
- Plain text files (UTF-8 encoding recommended)
- Any language supported
- Files will be concatenated and processed together

### Best Practices
- Use files with similar style/domain
- Ensure consistent language across files
- Larger datasets = better generalization
- Monitor for overfitting when adding data

## Vocabulary Modes

The system supports three vocabulary handling modes:

### 1. Keep (`'keep'`)
**Use when:** Resuming with the same data files

```python
VOCAB_MODE = 'keep'
```

- Loads existing vocabulary from `vocabulary.pkl`
- Ignores new words in the data
- Fastest option
- Model architecture stays unchanged

**Example:** You trained for 50 epochs, now want to train 30 more on the same data.

### 2. Extend (`'extend'`)
**Use when:** Adding new data files

```python
VOCAB_MODE = 'extend'
```

- Loads existing vocabulary
- Adds new words from new data files
- Adjusts model embedding and output layers
- Preserves learned weights for existing words
- Initializes random weights for new words

**Example:** You trained on Spanish book, now adding another Spanish book.

### 3. Rebuild (`'rebuild'`)
**Use when:** Starting fresh or changing preprocessing

```python
VOCAB_MODE = 'rebuild'
```

- Creates vocabulary from scratch
- Processes all data files
- Creates new model (previous weights lost)
- Use when changing tokenization or min_freq

**Example:** You want to change preprocessing rules or start fresh.

## Configuration Options

### In `config.py`

```python
# Data Configuration
DATA_FILES = ['data_in.txt']  # List of text files
RESUME_TRAINING = False       # True to continue from checkpoint
VOCAB_MODE = 'rebuild'        # 'keep', 'extend', or 'rebuild'

# Training Configuration
EPOCHS = 50                   # Epochs for new training
RESUME_EPOCHS = 30            # Epochs when resuming

# Model Files
MODEL_SAVE_PATH = 'next_word_model.pth'
VOCAB_SAVE_PATH = 'vocabulary.pkl'
```

### Important Notes

1. **EPOCHS vs RESUME_EPOCHS**
   - `EPOCHS`: Used when `RESUME_TRAINING = False`
   - `RESUME_EPOCHS`: Used when `RESUME_TRAINING = True`

2. **Vocabulary Size Changes**
   - `keep`: Vocab size stays the same
   - `extend`: Vocab size increases (if new words found)
   - `rebuild`: Vocab size may change completely

3. **Model Compatibility**
   - Changing `EMBEDDING_DIM`, `HIDDEN_DIM`, or `NUM_LAYERS` requires `VOCAB_MODE = 'rebuild'`
   - Otherwise, the model won't match the saved checkpoint

## Examples

### Example 1: Train Longer
You trained for 50 epochs but the model is still improving.

```python
# config.py
DATA_FILES = ['data_in.txt']
RESUME_TRAINING = True
RESUME_EPOCHS = 50  # Train 50 more epochs
VOCAB_MODE = 'keep'
```

**Result:** Trains from epoch 50 to epoch 100.

### Example 2: Add New Book
You have a trained model on one Spanish book, now adding another.

```python
# config.py
DATA_FILES = [
    'data_in.txt',      # Original file
    'new_book.txt'      # New file
]
RESUME_TRAINING = True
RESUME_EPOCHS = 30
VOCAB_MODE = 'extend'  # Add new words
```

**Result:** 
- Vocabulary expands with new words
- Model embeddings adjusted
- Trains for 30 more epochs on combined data

### Example 3: Fine-tune with More Data
You have multiple new files to add.

```python
# config.py
DATA_FILES = [
    'data_in.txt',
    'book2.txt',
    'book3.txt',
    'articles.txt'
]
RESUME_TRAINING = True
RESUME_EPOCHS = 40
VOCAB_MODE = 'extend'
LEARNING_RATE = 0.0001  # Lower LR for fine-tuning
```

**Result:**
- All files combined
- New vocabulary added
- Gentle learning rate for fine-tuning

### Example 4: Start Fresh with Multiple Files
You want to train from scratch on multiple books.

```python
# config.py
DATA_FILES = [
    'book1.txt',
    'book2.txt',
    'book3.txt'
]
RESUME_TRAINING = False
EPOCHS = 100
VOCAB_MODE = 'rebuild'  # Not used when starting fresh
```

**Result:** Fresh training on all three books.

## Pre-Training Summary

Before training starts, you'll see a comprehensive summary:

```
╔════════════════════════════════════════════════════════════╗
║           TRAINING CONFIGURATION SUMMARY                   ║
╚════════════════════════════════════════════════════════════╝

Training Mode: RESUME from epoch 50
Data Files (2):
  1. data_in.txt
  2. new_book.txt

Vocabulary Mode: extend (add new words to existing vocabulary)
Model: next_word_model.pth
Vocabulary: vocabulary.pkl

Model Architecture:
  ├─ Vocabulary Size: 14,832 → ? (will expand)
  ├─ Embedding Dim: 128
  ├─ Hidden Dim: 256
  ├─ Num Layers: 2
  └─ Dropout: 0.30

Training Parameters:
  ├─ Epochs: 50 → 80 (30 more)
  ├─ Batch Size: 64
  ├─ Learning Rate: 0.001
  ├─ Sequence Length: 10
  ├─ Validation Split: 20.0%
  └─ Device: cuda (NVIDIA GeForce RTX 3070 Ti Laptop GPU)

Previous Training History:
  └─ Train Loss: 2.6301 → Val Loss: 7.4256 (⚠️ overfitting)

═══════════════════════════════════════════════════════════════
Do you want to proceed? (yes/no):
```

You can review all settings and type `yes` to continue or `no` to cancel.

## Tips for Success

### Avoiding Overfitting
If you see high validation loss:
- Increase `DROPOUT` (try 0.5 or 0.6)
- Add more diverse training data
- Use early stopping
- Reduce model complexity

### Memory Issues
If you run out of GPU memory:
- Reduce `BATCH_SIZE`
- Reduce `HIDDEN_DIM` or `NUM_LAYERS`
- Use smaller `SEQUENCE_LENGTH`

### Slow Training
To speed up training:
- Increase `BATCH_SIZE` (if memory allows)
- Use GPU (`DEVICE = 'cuda'`)
- Reduce `VALIDATION_SPLIT` slightly

### Best Results
For best model quality:
- Use diverse, high-quality training data
- Train for enough epochs (watch validation loss)
- Use appropriate learning rate
- Monitor for overfitting
- Test on real examples frequently

## Troubleshooting

### "Could not find checkpoint files"
- Make sure `next_word_model.pth` and `vocabulary.pkl` exist
- Check file paths in `config.py`
- Set `RESUME_TRAINING = False` to start fresh

### "Model size mismatch"
- You changed `EMBEDDING_DIM`, `HIDDEN_DIM`, or `NUM_LAYERS`
- Set `VOCAB_MODE = 'rebuild'` to create new model
- Or restore original hyperparameters

### "Vocabulary size mismatch"
- Usually happens with `VOCAB_MODE = 'keep'` but data changed
- Use `VOCAB_MODE = 'extend'` instead
- Or use `VOCAB_MODE = 'rebuild'` for fresh start

### Out of Memory
- Reduce `BATCH_SIZE`
- Use `DEVICE = 'cpu'` (slower but uses RAM)
- Reduce model size parameters

## Workflow Examples

### Iterative Improvement Workflow
```
Day 1: Train initial model
  DATA_FILES = ['book1.txt']
  RESUME_TRAINING = False
  EPOCHS = 50

Day 2: Add more data
  DATA_FILES = ['book1.txt', 'book2.txt']
  RESUME_TRAINING = True
  RESUME_EPOCHS = 30
  VOCAB_MODE = 'extend'

Day 3: Add even more data
  DATA_FILES = ['book1.txt', 'book2.txt', 'book3.txt']
  RESUME_TRAINING = True
  RESUME_EPOCHS = 30
  VOCAB_MODE = 'extend'

Day 4: Fine-tune
  DATA_FILES = [...all books...]
  RESUME_TRAINING = True
  RESUME_EPOCHS = 20
  VOCAB_MODE = 'keep'
  LEARNING_RATE = 0.0005  # Reduce for fine-tuning
```

### Fresh Start Workflow
```
Option 1: Delete checkpoint files
  - Delete next_word_model.pth
  - Delete vocabulary.pkl
  - Run training normally

Option 2: Change save paths
  MODEL_SAVE_PATH = 'new_model.pth'
  VOCAB_SAVE_PATH = 'new_vocab.pkl'
  RESUME_TRAINING = False
```

---

**Happy Training! 🚀**

For more help, check:
- `README_TRAINING.md` - Training guide
- `README_PREDICTION.md` - Prediction guide
- `config.py` - All configuration options
