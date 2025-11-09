"""
Next Word Prediction - Training Script
======================================
Train an LSTM model to predict the next word in a sequence.
Supports both CPU and GPU training.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pickle
import re
from collections import Counter
import numpy as np
from tqdm import tqdm
import config

# Set random seeds for reproducibility
torch.manual_seed(42)
np.random.seed(42)


class TextDataset(Dataset):
    """Dataset for word sequences"""
    
    def __init__(self, sequences, targets):
        self.sequences = torch.LongTensor(sequences)
        self.targets = torch.LongTensor(targets)
    
    def __len__(self):
        return len(self.sequences)
    
    def __getitem__(self, idx):
        return self.sequences[idx], self.targets[idx]


class Vocabulary:
    """Build and manage vocabulary for text"""
    
    def __init__(self, min_freq=2):
        self.min_freq = min_freq
        self.word2idx = {'<PAD>': 0, '<UNK>': 1}
        self.idx2word = {0: '<PAD>', 1: '<UNK>'}
        self.word_counts = Counter()
    
    def build_vocab(self, tokens):
        """Build vocabulary from tokens"""
        self.word_counts = Counter(tokens)
        
        idx = 2  # Start after PAD and UNK
        for word, count in self.word_counts.items():
            if count >= self.min_freq:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
        
        print(f"Vocabulary size: {len(self.word2idx)} words")
        print(f"Most common words: {self.word_counts.most_common(10)}")
    
    def encode(self, word):
        """Convert word to index"""
        return self.word2idx.get(word, self.word2idx['<UNK>'])
    
    def decode(self, idx):
        """Convert index to word"""
        return self.idx2word.get(idx, '<UNK>')
    
    def __len__(self):
        return len(self.word2idx)


class LSTMNextWordPredictor(nn.Module):
    """LSTM-based next word prediction model"""
    
    def __init__(self, vocab_size, embedding_dim, hidden_dim, num_layers, dropout=0.3):
        super(LSTMNextWordPredictor, self).__init__()
        
        self.hidden_dim = hidden_dim
        self.num_layers = num_layers
        
        # Embedding layer: converts word indices to dense vectors
        self.embedding = nn.Embedding(vocab_size, embedding_dim, padding_idx=0)
        
        # LSTM layers: process sequences
        self.lstm = nn.LSTM(
            embedding_dim, 
            hidden_dim, 
            num_layers, 
            batch_first=True,
            dropout=dropout if num_layers > 1 else 0
        )
        
        # Dropout for regularization
        self.dropout = nn.Dropout(dropout)
        
        # Output layer: predict next word
        self.fc = nn.Linear(hidden_dim, vocab_size)
    
    def forward(self, x):
        """
        Forward pass
        x: (batch_size, sequence_length)
        """
        # Embed words: (batch_size, seq_len, embedding_dim)
        embedded = self.embedding(x)
        
        # Pass through LSTM: (batch_size, seq_len, hidden_dim)
        lstm_out, _ = self.lstm(embedded)
        
        # Take the last output: (batch_size, hidden_dim)
        last_output = lstm_out[:, -1, :]
        
        # Apply dropout
        dropped = self.dropout(last_output)
        
        # Predict next word: (batch_size, vocab_size)
        output = self.fc(dropped)
        
        return output


def tokenize_text(text):
    """Tokenize text into words"""
    # Convert to lowercase and split into words
    # Keep only alphabetic characters, numbers, and basic punctuation
    text = text.lower()
    # Split by whitespace and punctuation but keep words
    tokens = re.findall(r'\b\w+\b|[.,!?;:]', text)
    return tokens


def create_sequences(tokens, seq_length):
    """Create input sequences and targets"""
    sequences = []
    targets = []
    
    for i in range(len(tokens) - seq_length):
        seq = tokens[i:i + seq_length]
        target = tokens[i + seq_length]
        sequences.append(seq)
        targets.append(target)
    
    return sequences, targets


def prepare_data(file_paths, vocab, seq_length, vocab_mode='rebuild'):
    """Load and prepare data from multiple files"""
    print(f"\n{'='*60}")
    print("DATA PREPARATION")
    print(f"{'='*60}")
    
    all_text = ""
    
    # Read all text files
    print(f"Reading {len(file_paths)} file(s):")
    for file_path in file_paths:
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
                all_text += " " + text
                print(f"  ✓ {file_path}: {len(text)} characters")
        except FileNotFoundError:
            print(f"  ✗ {file_path}: File not found (skipping)")
    
    print(f"\nTotal text length: {len(all_text)} characters")
    
    # Tokenize
    print("Tokenizing text...")
    tokens = tokenize_text(all_text)
    print(f"Total tokens: {len(tokens)}")
    
    # Build or use existing vocabulary
    if vocab_mode == 'rebuild':
        print("Building new vocabulary from all data...")
        vocab.build_vocab(tokens)
    elif vocab_mode == 'keep':
        print("Using existing vocabulary (new words will be <UNK>)...")
        print(f"Vocabulary size: {len(vocab)} words (unchanged)")
    elif vocab_mode == 'extend':
        print("Extending vocabulary with new words...")
        # Count new tokens
        new_words = [word for word in tokens if word not in vocab.word2idx]
        new_word_counts = Counter(new_words)
        
        # Add new words to vocabulary
        idx = len(vocab.word2idx)
        added = 0
        for word, count in new_word_counts.items():
            if count >= vocab.min_freq:
                vocab.word2idx[word] = idx
                vocab.idx2word[idx] = word
                vocab.word_counts[word] = count
                idx += 1
                added += 1
        
        print(f"Added {added} new words to vocabulary")
        print(f"Vocabulary size: {len(vocab)} words")
    
    # Create sequences
    print(f"Creating sequences with length {seq_length}...")
    sequences, targets = create_sequences(tokens, seq_length)
    print(f"Total sequences: {len(sequences)}")
    
    # Convert to indices
    print("Converting to indices...")
    seq_indices = [[vocab.encode(word) for word in seq] for seq in sequences]
    target_indices = [vocab.encode(word) for word in targets]
    
    return seq_indices, target_indices


def load_checkpoint(model_path, vocab_path, device):
    """Load existing model and vocabulary for resuming training"""
    print(f"\n{'='*60}")
    print("LOADING CHECKPOINT")
    print(f"{'='*60}")
    
    # Load vocabulary
    with open(vocab_path, 'rb') as f:
        vocab = pickle.load(f)
    print(f"✓ Vocabulary loaded: {len(vocab)} words")
    
    # Load model checkpoint
    checkpoint = torch.load(model_path, map_location=device)
    model_config = checkpoint['config']
    
    # Create model
    model = LSTMNextWordPredictor(
        vocab_size=model_config['vocab_size'],
        embedding_dim=model_config['embedding_dim'],
        hidden_dim=model_config['hidden_dim'],
        num_layers=model_config['num_layers'],
        dropout=model_config['dropout']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    print(f"✓ Model loaded from: {model_path}")
    
    # Load optimizer state if available
    optimizer_state = checkpoint.get('optimizer_state_dict', None)
    start_epoch = checkpoint.get('epoch', 0)
    train_losses = checkpoint.get('train_losses', [])
    val_losses = checkpoint.get('val_losses', [])
    
    print(f"✓ Previous training: {start_epoch} epochs completed")
    if train_losses:
        print(f"✓ Best train loss: {min(train_losses):.4f}")
        print(f"✓ Best val loss: {min(val_losses):.4f}")
    
    return model, vocab, model_config, optimizer_state, start_epoch, train_losses, val_losses


def print_training_summary(config_dict):
    """Print a summary of what the training will do"""
    print("\n" + "="*60)
    print("TRAINING SUMMARY")
    print("="*60)
    
    mode = "RESUME TRAINING" if config_dict['resume'] else "TRAIN FROM SCRATCH"
    print(f"\nMode: {mode}")
    
    print(f"\n📁 Data Configuration:")
    print(f"   Files: {len(config_dict['data_files'])} file(s)")
    for i, file in enumerate(config_dict['data_files'], 1):
        print(f"     {i}. {file}")
    print(f"   Sequence length: {config_dict['sequence_length']} words")
    
    if config_dict['resume']:
        print(f"\n🔄 Resume Configuration:")
        print(f"   Load from: {config_dict['model_path']}")
        print(f"   Vocabulary mode: {config_dict['vocab_mode']}")
        print(f"   Additional epochs: {config_dict['resume_epochs']}")
        print(f"   Total epochs: {config_dict['start_epoch']} (previous) + {config_dict['resume_epochs']} (new)")
    else:
        print(f"\n🆕 New Training:")
        print(f"   Starting from scratch")
        print(f"   Total epochs: {config_dict['epochs']}")
    
    print(f"\n🧠 Model Architecture:")
    print(f"   Embedding dim: {config_dict['embedding_dim']}")
    print(f"   Hidden dim: {config_dict['hidden_dim']}")
    print(f"   LSTM layers: {config_dict['num_layers']}")
    print(f"   Dropout: {config_dict['dropout']}")
    
    print(f"\n⚙️ Training Configuration:")
    print(f"   Device: {config_dict['device']}")
    print(f"   Batch size: {config_dict['batch_size']}")
    print(f"   Learning rate: {config_dict['learning_rate']}")
    print(f"   Validation split: {config_dict['validation_split']*100:.0f}%")
    
    print(f"\n💾 Output:")
    print(f"   Model: {config_dict['model_path']}")
    print(f"   Vocabulary: {config_dict['vocab_path']}")
    
    # Warning for rebuild mode with resume training
    if config_dict['resume'] and config_dict['vocab_mode'] == 'rebuild':
        print("\n" + "⚠"*30)
        print("⚠️  WARNING: REBUILD MODE WILL DISCARD PREVIOUS TRAINING!")
        print("⚠"*30)
        print("\nYou are using VOCAB_MODE='rebuild' with RESUME_TRAINING=True.")
        print("This means:")
        print("  ❌ Previous model will be DISCARDED (all learned weights lost)")
        print("  ❌ Previous training effort will be LOST")
        print("  ❌ You will start training from scratch with random weights")
        print("  ✅ New vocabulary will be built from all data files")
        print("\nIf you want to KEEP your previous training:")
        print("  → Change VOCAB_MODE to 'extend' in config.py")
        print("  → This will preserve learned weights and add new words")
    
    print("\n" + "="*60)
    print("EXPECTED OUTCOME:")
    print("="*60)
    
    if config_dict['resume']:
        print("\nThe training will:")
        print(f"  1. Load existing model from '{config_dict['model_path']}'")
        print(f"  2. Load/update vocabulary based on '{config_dict['vocab_mode']}' mode")
        print(f"  3. Load data from {len(config_dict['data_files'])} file(s)")
        print(f"  4. Continue training for {config_dict['resume_epochs']} more epochs")
        print(f"  5. Save updated model and vocabulary")
    else:
        print("\nThe training will:")
        print(f"  1. Load data from {len(config_dict['data_files'])} file(s)")
        print(f"  2. Build vocabulary from scratch")
        print(f"  3. Create new LSTM model")
        print(f"  4. Train for {config_dict['epochs']} epochs")
        print(f"  5. Save model and vocabulary")
    
    print("\n" + "="*60)
    
    # Wait for user confirmation
    response = input("\nProceed with training? (yes/no): ").strip().lower()
    if response not in ['yes', 'y']:
        print("\nTraining cancelled.")
        return False
    
    return True
    
def train_model(model, train_loader, val_loader, device, epochs, lr, start_epoch=0, optimizer_state=None):
    """Train the model"""
    print(f"\n{'='*60}")
    print("TRAINING")
    print(f"{'='*60}")
    print(f"Device: {device}")
    print(f"Starting epoch: {start_epoch + 1}")
    print(f"Epochs to train: {epochs}")
    print(f"Learning rate: {lr}")
    print(f"Training batches: {len(train_loader)}")
    print(f"Validation batches: {len(val_loader)}")
    
    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)
    
    # Load optimizer state if resuming
    if optimizer_state is not None:
        try:
            optimizer.load_state_dict(optimizer_state)
            print("✓ Optimizer state loaded (continuing with momentum)")
        except:
            print("⚠ Could not load optimizer state (starting fresh)")
    
    # Training history
    train_losses = []
    val_losses = []
    
    for epoch in range(epochs):
        # Training phase
        model.train()
        train_loss = 0
        train_correct = 0
        train_total = 0
        
        current_epoch = start_epoch + epoch + 1
        train_pbar = tqdm(train_loader, desc=f'Epoch {current_epoch}/{start_epoch + epochs} [Train]')
        for sequences, targets in train_pbar:
            sequences = sequences.to(device)
            targets = targets.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(sequences)
            loss = criterion(outputs, targets)
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Statistics
            train_loss += loss.item()
            _, predicted = torch.max(outputs, 1)
            train_total += targets.size(0)
            train_correct += (predicted == targets).sum().item()
            
            train_pbar.set_postfix({'loss': f'{loss.item():.4f}'})
        
        avg_train_loss = train_loss / len(train_loader)
        train_accuracy = 100 * train_correct / train_total
        train_losses.append(avg_train_loss)
        
        # Validation phase
        model.eval()
        val_loss = 0
        val_correct = 0
        val_total = 0
        
        with torch.no_grad():
            for sequences, targets in val_loader:
                sequences = sequences.to(device)
                targets = targets.to(device)
                
                outputs = model(sequences)
                loss = criterion(outputs, targets)
                
                val_loss += loss.item()
                _, predicted = torch.max(outputs, 1)
                val_total += targets.size(0)
                val_correct += (predicted == targets).sum().item()
        
        avg_val_loss = val_loss / len(val_loader)
        val_accuracy = 100 * val_correct / val_total
        val_losses.append(avg_val_loss)
        
        print(f'Epoch {current_epoch}/{start_epoch + epochs}:')
        print(f'  Train Loss: {avg_train_loss:.4f}, Train Acc: {train_accuracy:.2f}%')
        print(f'  Val Loss: {avg_val_loss:.4f}, Val Acc: {val_accuracy:.2f}%')
        print()
    
    return train_losses, val_losses, optimizer


def main():
    print("="*60)
    print("NEXT WORD PREDICTION - TRAINING")
    print("="*60)
    
    # Device configuration
    if config.DEVICE == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(config.DEVICE)
    
    print(f"\nUsing device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Prepare configuration summary
    start_epoch = 0
    optimizer_state = None
    train_losses_prev = []
    val_losses_prev = []
    
    training_config = {
        'resume': config.RESUME_TRAINING,
        'data_files': config.DATA_FILES,
        'sequence_length': config.SEQUENCE_LENGTH,
        'vocab_mode': config.VOCAB_MODE,
        'model_path': config.MODEL_SAVE_PATH,
        'vocab_path': config.VOCAB_SAVE_PATH,
        'embedding_dim': config.EMBEDDING_DIM,
        'hidden_dim': config.HIDDEN_DIM,
        'num_layers': config.NUM_LAYERS,
        'dropout': config.DROPOUT,
        'batch_size': config.BATCH_SIZE,
        'learning_rate': config.LEARNING_RATE,
        'validation_split': config.VALIDATION_SPLIT,
        'device': device,
        'start_epoch': 0,
        'epochs': config.EPOCHS,
        'resume_epochs': config.RESUME_EPOCHS
    }
    
    # Check if resuming training
    if config.RESUME_TRAINING:
        try:
            # Load existing model and vocabulary
            model, vocab, model_config, optimizer_state, start_epoch, train_losses_prev, val_losses_prev = load_checkpoint(
                config.MODEL_SAVE_PATH,
                config.VOCAB_SAVE_PATH,
                device
            )
            training_config['start_epoch'] = start_epoch
            
            # Update config with loaded values if rebuilding vocab
            if config.VOCAB_MODE != 'rebuild':
                training_config['embedding_dim'] = model_config['embedding_dim']
                training_config['hidden_dim'] = model_config['hidden_dim']
                training_config['num_layers'] = model_config['num_layers']
                training_config['dropout'] = model_config['dropout']
            
        except FileNotFoundError:
            print(f"\n⚠ Warning: Could not find checkpoint files")
            print(f"   Model: {config.MODEL_SAVE_PATH}")
            print(f"   Vocab: {config.VOCAB_SAVE_PATH}")
            print("\nFalling back to training from scratch...")
            config.RESUME_TRAINING = False
            training_config['resume'] = False
            vocab = Vocabulary(min_freq=2)
            model = None
    else:
        vocab = Vocabulary(min_freq=2)
        model = None
    
    # Print training summary and get confirmation
    if not print_training_summary(training_config):
        return
    
    # Prepare data
    sequences, targets = prepare_data(
        config.DATA_FILES, 
        vocab, 
        config.SEQUENCE_LENGTH,
        config.VOCAB_MODE if config.RESUME_TRAINING else 'rebuild'
    )
    
    # Split into train and validation
    split_idx = int(len(sequences) * (1 - config.VALIDATION_SPLIT))
    train_sequences = sequences[:split_idx]
    train_targets = targets[:split_idx]
    val_sequences = sequences[split_idx:]
    val_targets = targets[split_idx:]
    
    print(f"\nTrain samples: {len(train_sequences)}")
    print(f"Validation samples: {len(val_sequences)}")
    
    # Create datasets and dataloaders
    train_dataset = TextDataset(train_sequences, train_targets)
    val_dataset = TextDataset(val_sequences, val_targets)
    
    train_loader = DataLoader(
        train_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=True,
        num_workers=0
    )
    val_loader = DataLoader(
        val_dataset, 
        batch_size=config.BATCH_SIZE, 
        shuffle=False,
        num_workers=0
    )
    
    # Create or update model
    if model is None or config.VOCAB_MODE == 'rebuild':
        # Create new model
        model = LSTMNextWordPredictor(
            vocab_size=len(vocab),
            embedding_dim=config.EMBEDDING_DIM,
            hidden_dim=config.HIDDEN_DIM,
            num_layers=config.NUM_LAYERS,
            dropout=config.DROPOUT
        ).to(device)
        
        # Reset optimizer state when creating new model
        optimizer_state = None
        start_epoch = 0
        
        print(f"\n{'='*60}")
        print("MODEL ARCHITECTURE")
        print(f"{'='*60}")
        print(model)
        print(f"\nTotal parameters: {sum(p.numel() for p in model.parameters()):,}")
    elif config.VOCAB_MODE == 'extend':
        # Adjust embedding layer for extended vocabulary
        old_vocab_size = model.embedding.num_embeddings
        new_vocab_size = len(vocab)
        
        if new_vocab_size > old_vocab_size:
            print(f"\n⚙️ Adjusting model for extended vocabulary: {old_vocab_size} → {new_vocab_size}")
            
            # Create new embedding layer
            old_embeddings = model.embedding.weight.data
            new_embedding = nn.Embedding(new_vocab_size, config.EMBEDDING_DIM, padding_idx=0).to(device)
            
            # Copy old embeddings
            new_embedding.weight.data[:old_vocab_size] = old_embeddings
            model.embedding = new_embedding
            
            # Adjust output layer
            old_fc_weight = model.fc.weight.data
            old_fc_bias = model.fc.bias.data
            new_fc = nn.Linear(config.HIDDEN_DIM, new_vocab_size).to(device)
            
            new_fc.weight.data[:old_vocab_size] = old_fc_weight
            new_fc.bias.data[:old_vocab_size] = old_fc_bias
            model.fc = new_fc
            
            # Reset optimizer state since model structure changed
            optimizer_state = None
            
            print(f"✓ Model adjusted for {new_vocab_size - old_vocab_size} new words")
            print(f"⚠ Optimizer state reset (model structure changed)")
    
    # Determine number of epochs
    epochs_to_train = config.RESUME_EPOCHS if config.RESUME_TRAINING else config.EPOCHS
    
    # Train model
    train_losses, val_losses, optimizer = train_model(
        model, 
        train_loader, 
        val_loader, 
        device, 
        epochs_to_train, 
        config.LEARNING_RATE,
        start_epoch=start_epoch,
        optimizer_state=optimizer_state
    )
    
    # Combine with previous losses if resuming
    if config.RESUME_TRAINING and train_losses_prev:
        all_train_losses = train_losses_prev + train_losses
        all_val_losses = val_losses_prev + val_losses
    else:
        all_train_losses = train_losses
        all_val_losses = val_losses
    
    # Save model and vocabulary
    print(f"\n{'='*60}")
    print("SAVING MODEL")
    print(f"{'='*60}")
    
    # Save model with all information
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': start_epoch + epochs_to_train,
        'train_losses': all_train_losses,
        'val_losses': all_val_losses,
        'config': {
            'vocab_size': len(vocab),
            'embedding_dim': config.EMBEDDING_DIM,
            'hidden_dim': config.HIDDEN_DIM,
            'num_layers': config.NUM_LAYERS,
            'dropout': config.DROPOUT,
            'sequence_length': config.SEQUENCE_LENGTH
        }
    }, config.MODEL_SAVE_PATH)
    print(f"Model saved to: {config.MODEL_SAVE_PATH}")
    
    # Save vocabulary
    with open(config.VOCAB_SAVE_PATH, 'wb') as f:
        pickle.dump(vocab, f)
    print(f"Vocabulary saved to: {config.VOCAB_SAVE_PATH}")
    
    print(f"\n{'='*60}")
    print("TRAINING COMPLETE!")
    print(f"{'='*60}")
    print(f"\nTotal epochs trained: {start_epoch + epochs_to_train}")
    print(f"Final training loss: {train_losses[-1]:.4f}")
    print(f"Final validation loss: {val_losses[-1]:.4f}")
    
    # Check for overfitting
    loss_ratio = val_losses[-1] / train_losses[-1]
    if loss_ratio > 2.0:
        print(f"\n⚠️  WARNING: Overfitting detected!")
        print(f"   Val loss is {loss_ratio:.2f}x higher than train loss")
        print(f"   Consider: increasing dropout, reducing model size, or adding more data")
    
    print("\nYou can now use 'predict_next_word.py' to make predictions!")


if __name__ == "__main__":
    main()
