# Next Word Prediction with LSTM

## 📚 Overview

This project trains an LSTM neural network to predict the next word in a Spanish text sequence (Isaac Asimov's "El Robot Completo"). It uses PyTorch with configurable CPU/GPU support.

## 🎯 Features

- ✅ **Word-level tokenization** - Easy to understand predictions
- ✅ **LSTM architecture** - Good for sequential data
- ✅ **CPU/GPU support** - Configurable via `config.py`
- ✅ **Saved model** - Train once, use many times
- ✅ **Interactive predictions** - Test in real-time
- ✅ **Text generation** - Generate multiple words
- ✅ **Top-k predictions** - See multiple possibilities

## 📁 Files

```
config.py              - Configuration (device, hyperparameters)
train_next_word.py     - Training script
predict_next_word.py   - Prediction script
data_in.txt           - Training data (Spanish text)
next_word_model.pth   - Saved model (created after training)
vocabulary.pkl        - Saved vocabulary (created after training)
```

## ⚙️ Configuration

Edit `config.py` to customize:

```python
# Device selection
DEVICE = 'cpu'          # Options: 'cpu', 'cuda', 'auto'

# Data
SEQUENCE_LENGTH = 5     # Number of words for context

# Model architecture
EMBEDDING_DIM = 128     # Word embedding size
HIDDEN_DIM = 256        # LSTM hidden state size
NUM_LAYERS = 2          # Number of LSTM layers
DROPOUT = 0.3           # Dropout rate

# Training
BATCH_SIZE = 64         # Batch size
EPOCHS = 50             # Number of epochs
LEARNING_RATE = 0.001   # Learning rate
```

### 🖥️ CPU vs GPU

**To use CPU** (default):
```python
DEVICE = 'cpu'
```

**To use GPU** (if available):
```python
DEVICE = 'cuda'
```

**Auto-detect** (use GPU if available, else CPU):
```python
DEVICE = 'auto'
```

## 🚀 Usage

### 1️⃣ Train the Model

```bash
python train_next_word.py
```

**What happens:**
1. Loads `data_in.txt`
2. Tokenizes text into words
3. Builds vocabulary
4. Creates word sequences
5. Trains LSTM model
6. Saves model and vocabulary

**Expected output:**
```
============================================================
NEXT WORD PREDICTION - TRAINING
============================================================

Using device: cpu

============================================================
DATA PREPARATION
============================================================
Reading file: data_in.txt
Text length: 1234567 characters
Tokenizing text...
Total tokens: 200000
Building vocabulary...
Vocabulary size: 15000 words

============================================================
TRAINING
============================================================
Device: cpu
Epochs: 50
Training batches: 2500

Epoch 1/50:
  Train Loss: 6.8234, Train Acc: 12.45%
  Val Loss: 6.2134, Val Acc: 15.23%

Epoch 2/50:
  Train Loss: 5.9234, Train Acc: 18.67%
  ...

============================================================
TRAINING COMPLETE!
============================================================

Final training loss: 3.2145
Final validation loss: 3.4567

You can now use 'predict.py' to make predictions!
```

**Training time:**
- CPU: ~10-30 minutes (depending on CPU)
- GPU (RTX 3070 Ti): ~2-5 minutes

### 2️⃣ Make Predictions

```bash
python predict_next_word.py
```

**Interactive mode:**
```
============================================================
INTERACTIVE PREDICTION MODE
============================================================
Enter text (at least 5 words) to predict next word
Commands:
  'generate <text>' - Generate multiple words
  'quit' or 'exit' - Exit
============================================================

Input text: un robot no debe dañar

Input context: un robot no debe dañar

Top 5 predictions:
1. a                    (25.34%)
2. ningún               (18.67%)
3. al                   (12.45%)
4. los                  (9.23%)
5. su                   (7.89%)

Input text: las tres leyes de la

Input context: las tres leyes de la

Top 5 predictions:
1. robótica             (45.23%)
2. humanidad            (15.67%)
3. física               (8.34%)
4. vida                 (6.12%)
5. naturaleza           (4.89%)

Input text: generate isaac asimov escribió

Generating text from: 'isaac asimov escribió'

Generated text:
isaac asimov escribió muchas historias sobre robots y la 
inteligencia artificial en el futuro de la humanidad y los 
seres humanos que viven en planetas lejanos
```

## 🧠 How It Works

### Architecture

```
Input Sequence (5 words)
         ↓
   [Embedding Layer]
   Convert words to vectors (128-dim)
         ↓
   [LSTM Layer 1]
   Process sequence (256 hidden units)
         ↓
   [LSTM Layer 2]
   Learn patterns (256 hidden units)
         ↓
   [Dropout]
   Prevent overfitting
         ↓
   [Linear Layer]
   Predict next word (vocab_size outputs)
         ↓
   [Softmax]
   Convert to probabilities
```

### Training Process

1. **Tokenization**: Split text into words
   ```
   "Un robot no debe dañar a ningún ser"
   → ["un", "robot", "no", "debe", "dañar", "a", "ningún", "ser"]
   ```

2. **Create Sequences**: Sliding window of N words
   ```
   Input: ["un", "robot", "no", "debe", "dañar"]  →  Target: "a"
   Input: ["robot", "no", "debe", "dañar", "a"]   →  Target: "ningún"
   ```

3. **Encode**: Convert words to numbers
   ```
   "un" → 45, "robot" → 267, ...
   ```

4. **Train**: LSTM learns patterns
   - Forward pass: Predict next word
   - Calculate loss: How wrong was prediction?
   - Backward pass: Adjust weights
   - Repeat for all sequences

5. **Save**: Store model and vocabulary for later use

### Prediction Process

1. **Input**: User provides text
2. **Tokenize**: Split into words
3. **Encode**: Convert to indices
4. **Predict**: LSTM outputs probabilities for all words
5. **Decode**: Convert top predictions back to words
6. **Display**: Show most likely next words

## 📊 Model Performance

**Metrics to watch:**

- **Training Loss**: Should decrease over epochs (target: < 3.0)
- **Validation Loss**: Should decrease but stay close to training loss
- **Accuracy**: Percentage of correct predictions (target: > 20-30%)

**Good signs:**
- ✅ Loss decreasing steadily
- ✅ Validation loss close to training loss
- ✅ Reasonable predictions in interactive mode

**Warning signs:**
- ⚠️ Validation loss >> Training loss (overfitting)
- ⚠️ Loss not decreasing (learning rate too high/low)
- ⚠️ Nonsensical predictions (model needs more training)

## 🎮 Examples

### Example 1: Asimov's Laws
```
Input: "un robot no debe dañar"
Predictions:
  1. a (32.5%) ✓ Correct!
  2. ningún (18.2%)
  3. al (12.1%)
```

### Example 2: Three Laws
```
Input: "las tres leyes de la"
Predictions:
  1. robótica (52.3%) ✓ Correct!
  2. física (15.7%)
  3. naturaleza (8.9%)
```

### Example 3: Text Generation
```
Seed: "isaac asimov escribió"
Generated: "isaac asimov escribió muchas historias sobre robots 
que tienen inteligencia artificial y pueden pensar como los 
seres humanos pero deben obedecer las tres leyes"
```

## 🔧 Troubleshooting

### Issue: Out of Memory (GPU)
**Solution**: Reduce `BATCH_SIZE` in `config.py`
```python
BATCH_SIZE = 32  # Instead of 64
```

### Issue: Model not learning (loss not decreasing)
**Solutions**:
1. Increase `EPOCHS` (try 100)
2. Adjust `LEARNING_RATE` (try 0.01 or 0.0001)
3. Increase model size:
   ```python
   HIDDEN_DIM = 512
   NUM_LAYERS = 3
   ```

### Issue: Overfitting (val_loss >> train_loss)
**Solutions**:
1. Increase `DROPOUT` (try 0.5)
2. Reduce model complexity:
   ```python
   HIDDEN_DIM = 128
   NUM_LAYERS = 2
   ```
3. Add more training data

### Issue: Predictions don't make sense
**Solutions**:
1. Train longer (more epochs)
2. Check vocabulary size (should be > 5000)
3. Ensure data quality
4. Lower temperature for more conservative predictions

## 🎓 Understanding the Code

### Key Components

**1. Vocabulary Class**
- Builds word ↔ index mapping
- Handles unknown words with `<UNK>` token
- Filters rare words (min_freq=2)

**2. LSTM Model**
- `Embedding`: Converts word indices to vectors
- `LSTM`: Processes sequences, learns patterns
- `Linear`: Outputs probability for each word

**3. Training Loop**
- Processes batches of sequences
- Calculates loss (cross-entropy)
- Updates weights via backpropagation
- Validates on held-out data

**4. Prediction**
- Loads saved model
- Encodes input text
- Runs forward pass
- Applies temperature for sampling
- Returns top-k predictions

## 🚀 Advanced Usage

### Change Sequence Length
```python
# In config.py
SEQUENCE_LENGTH = 10  # More context = better predictions (but slower)
```

### Adjust Temperature
```python
# In config.py
TEMPERATURE = 0.5  # Lower = more conservative (less random)
TEMPERATURE = 1.5  # Higher = more creative (more random)
```

### Train on Different Data
1. Replace `data_in.txt` with your text
2. Adjust `config.py` if needed
3. Run `python train_next_word.py`

### Use the Model Programmatically
```python
from predict_next_word import load_model_and_vocab, predict_next_word
import torch

device = torch.device('cpu')
model, vocab, seq_len = load_model_and_vocab(
    'next_word_model.pth', 
    'vocabulary.pkl', 
    device
)

predictions, _ = predict_next_word(
    model, vocab, "tu texto aquí", seq_len, device
)

for word, prob in predictions:
    print(f"{word}: {prob*100:.2f}%")
```

## 📈 Next Steps

1. **Experiment with hyperparameters** - Try different values
2. **Add more data** - Bigger corpus = better model
3. **Try different architectures** - GRU, Transformer, etc.
4. **Add beam search** - Better text generation
5. **Fine-tune on specific domain** - Science fiction, news, etc.
6. **Build a web interface** - Flask/FastAPI app
7. **Deploy as API** - REST endpoint for predictions

## 📚 References

- **LSTM Paper**: [Long Short-Term Memory](https://www.bioinf.jku.at/publications/older/2604.pdf)
- **PyTorch Tutorial**: https://pytorch.org/tutorials/
- **Text Generation**: https://pytorch.org/tutorials/intermediate/char_rnn_generation_tutorial.html

---

**🎉 Happy Predicting!**
