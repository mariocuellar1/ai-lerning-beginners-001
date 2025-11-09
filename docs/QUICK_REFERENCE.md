# Quick Reference: Resume Training & Multi-File Support

## 🎯 What You Asked For

You wanted to:
1. ✅ Continue training from a saved `.pth` file
2. ✅ Add new data files and keep training

Both features are now **fully implemented and tested**!

## 🚀 How to Use Resume Training

### Option 1: Train Longer (Same Data)

**Scenario**: You trained for 50 epochs, want to train 30 more.

**Steps**:
1. Edit `config.py`:
   ```python
   DATA_FILES = ['data_in.txt']  # Same file(s)
   RESUME_TRAINING = True
   RESUME_EPOCHS = 30            # Train 30 more epochs
   VOCAB_MODE = 'keep'           # Keep same vocabulary
   ```

2. Run training:
   ```bash
   python train_next_word.py
   ```

3. You'll see a summary. Type `yes` to proceed.

**Result**: Trains from epoch 50 to epoch 80, preserving all progress.

---

### Option 2: Add New Data Files

**Scenario**: You have a model trained on one Spanish book, want to add another.

**Steps**:
1. Edit `config.py`:
   ```python
   DATA_FILES = [
       'data_in.txt',      # Original data
       'new_book.txt'      # NEW: Add this file
   ]
   RESUME_TRAINING = True
   RESUME_EPOCHS = 30
   VOCAB_MODE = 'extend'   # Add new words to vocabulary
   ```

2. Run training:
   ```bash
   python train_next_word.py
   ```

3. Review the summary showing both files, type `yes` to proceed.

**Result**: 
- Vocabulary expands with new words from `new_book.txt`
- Model embeddings automatically adjusted
- Trains for 30 more epochs on **both** files combined

---

## 📋 Configuration Cheat Sheet

### config.py Settings

| Setting | Options | When to Use |
|---------|---------|-------------|
| `DATA_FILES` | `['file1.txt', 'file2.txt']` | List all text files to use |
| `RESUME_TRAINING` | `True` / `False` | `True` to continue, `False` for new training |
| `VOCAB_MODE` | `'keep'` | Same data, no new words |
| | `'extend'` | Adding new data files |
| | `'rebuild'` | Starting completely fresh |
| `EPOCHS` | `50` | Used when `RESUME_TRAINING = False` |
| `RESUME_EPOCHS` | `30` | Used when `RESUME_TRAINING = True` |

---

## 🎯 Common Scenarios

### Scenario 1: "I want to train my model for 30 more epochs"

```python
RESUME_TRAINING = True
RESUME_EPOCHS = 30
VOCAB_MODE = 'keep'
DATA_FILES = ['data_in.txt']  # Same as before
```

---

### Scenario 2: "I want to add 2 new Spanish books and continue training"

```python
RESUME_TRAINING = True
RESUME_EPOCHS = 40
VOCAB_MODE = 'extend'
DATA_FILES = [
    'data_in.txt',      # Original
    'book2.txt',        # New book 1
    'book3.txt'         # New book 2
]
```

---

### Scenario 3: "I want to fine-tune with a lower learning rate"

```python
RESUME_TRAINING = True
RESUME_EPOCHS = 20
VOCAB_MODE = 'keep'
LEARNING_RATE = 0.0005  # Reduced from 0.001
DATA_FILES = ['data_in.txt']
```

---

### Scenario 4: "I want to start over with multiple books"

```python
RESUME_TRAINING = False
EPOCHS = 100
DATA_FILES = [
    'book1.txt',
    'book2.txt',
    'book3.txt'
]
```

---

## 🔍 Pre-Training Summary

Before training starts, you'll see a detailed summary like this:

```
╔════════════════════════════════════════════════════════════╗
║           TRAINING CONFIGURATION SUMMARY                   ║
╚════════════════════════════════════════════════════════════╝

Training Mode: RESUME from epoch 50

📁 Data Configuration:
   Files: 2 file(s)
     1. data_in.txt
     2. new_book.txt
   Sequence length: 5 words

🔄 Resume Training:
   Loading checkpoint: next_word_model.pth
   Vocabulary mode: extend (add new words to existing vocabulary)
   Starting from epoch: 50
   Training for: 30 more epochs (→ epoch 80)

🧠 Model Architecture:
   Embedding dim: 128
   Hidden dim: 256
   LSTM layers: 2
   Dropout: 0.3
   Current vocab size: 9,209

⚙️ Training Configuration:
   Device: cuda (NVIDIA GeForce RTX 3070 Ti Laptop GPU)
   Batch size: 64
   Learning rate: 0.001
   Validation split: 10%

════════════════════════════════════════════════════════════

Proceed with training? (yes/no):
```

- Type `yes` to start training
- Type `no` to cancel and adjust settings

---

## 🛠️ Useful Commands

### Check Checkpoint Status
```bash
python test_resume.py
```
Shows:
- Model file status
- Vocabulary info
- Current config settings
- Recommendations

### Upgrade Old Checkpoint
If you have an old checkpoint (before this update):
```bash
python upgrade_checkpoint.py
```

### Start Training
```bash
python train_next_word.py
```

### Make Predictions
```bash
python predict_next_word.py
```

---

## ⚠️ Important Notes

### Vocabulary Modes

1. **'keep'**: 
   - ✅ Use when: Same data files, training longer
   - ⚠️ Don't use when: Adding new files (new words will be ignored)

2. **'extend'**:
   - ✅ Use when: Adding new data files
   - ⚠️ Note: Model will be adjusted, new words start with random embeddings

3. **'rebuild'**:
   - ✅ Use when: Starting fresh or changing preprocessing
   - ⚠️ Warning: Previous model weights will be lost!

### Checkpoint Files

Your model requires 2 files:
- `next_word_model.pth` - Model weights, optimizer state, training history
- `vocabulary.pkl` - Word-to-index mappings

**Both must exist** to resume training!

---

## 📊 What Happens During Resume

1. **Loads checkpoint**: Restores model weights, optimizer, epoch number
2. **Loads/adjusts vocabulary**: Based on `VOCAB_MODE` setting
3. **Processes data**: Reads all files in `DATA_FILES`
4. **Adjusts model** (if needed): For extended vocabulary
5. **Continues training**: From the last epoch
6. **Saves progress**: Updates checkpoint with new state

---

## 🎯 Real Example

### Your Current Situation
- ✅ Trained model: 50 epochs on `data_in.txt` (Spanish Asimov book)
- ✅ Checkpoint upgraded to new format
- ✅ Vocabulary: 9,209 words
- 📊 Some overfitting observed (val_loss higher than train_loss)

### What You Can Do Right Now

**Option A: Train Longer**
```python
# config.py
RESUME_TRAINING = True
RESUME_EPOCHS = 30
VOCAB_MODE = 'keep'
```

**Option B: Add More Data (Recommended for Overfitting)**
```python
# config.py
DATA_FILES = ['data_in.txt', 'another_spanish_book.txt']
RESUME_TRAINING = True
RESUME_EPOCHS = 40
VOCAB_MODE = 'extend'
DROPOUT = 0.5  # Increase dropout to help with overfitting
```

**Option C: Fine-Tune**
```python
# config.py
RESUME_TRAINING = True
RESUME_EPOCHS = 20
VOCAB_MODE = 'keep'
LEARNING_RATE = 0.0003  # Much lower learning rate
```

---

## ✅ Verification

To verify everything is working:

1. **Check checkpoint**:
   ```bash
   python test_resume.py
   ```
   Should show: "✓ Checkpoint is compatible with resume training!"

2. **Review configuration**:
   Edit `config.py` and set your desired settings

3. **Dry run**:
   ```bash
   python train_next_word.py
   ```
   Review the summary, type `no` to cancel

4. **Actual run**:
   ```bash
   python train_next_word.py
   ```
   Review the summary, type `yes` to proceed

---

## 🎓 Learning Points

### What You've Learned
- ✅ How to save and load model checkpoints
- ✅ How to resume training from a checkpoint
- ✅ How to handle vocabulary changes
- ✅ How to train on multiple data files
- ✅ How to preserve optimizer state
- ✅ How to track training history across sessions

### Production Features You Now Have
- ✅ Checkpoint system with full state preservation
- ✅ Multi-file training pipeline
- ✅ Vocabulary management system
- ✅ Pre-training validation and confirmation
- ✅ Backward compatibility (checkpoint upgrade tool)
- ✅ Comprehensive logging and status reporting

---

**You're all set! 🎉**

Your system now supports professional ML workflows:
- Iterative training ✓
- Data augmentation ✓
- Model persistence ✓
- Reproducible experiments ✓

Start with `python train_next_word.py` to continue your training!
