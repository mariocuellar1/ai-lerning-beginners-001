"""
Next Word Prediction - Prediction Script
========================================
Load trained model and predict next words from input text.
"""

import torch
import torch.nn as nn
import pickle
import re
import config
from train_next_word import LSTMNextWordPredictor, tokenize_text, Vocabulary


def load_model_and_vocab(model_path, vocab_path, device):
    """Load trained model and vocabulary"""
    print(f"\n{'='*60}")
    print("LOADING MODEL")
    print(f"{'='*60}")
    
    # Load vocabulary
    with open(vocab_path, 'rb') as f:
        vocab = pickle.load(f)
    print(f"Vocabulary loaded: {len(vocab)} words")
    
    # Load model
    checkpoint = torch.load(model_path, map_location=device)
    model_config = checkpoint['config']
    
    model = LSTMNextWordPredictor(
        vocab_size=model_config['vocab_size'],
        embedding_dim=model_config['embedding_dim'],
        hidden_dim=model_config['hidden_dim'],
        num_layers=model_config['num_layers'],
        dropout=model_config['dropout']
    ).to(device)
    
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"Model loaded from: {model_path}")
    print(f"Sequence length: {model_config['sequence_length']}")
    
    return model, vocab, model_config['sequence_length']


def predict_next_word(model, vocab, input_text, sequence_length, device, top_k=5, temperature=1.0):
    """
    Predict next word(s) given input text
    
    Args:
        model: Trained model
        vocab: Vocabulary object
        input_text: Input text string
        sequence_length: Required sequence length
        device: CPU or GPU
        top_k: Number of top predictions to return
        temperature: Sampling temperature (higher = more random)
    """
    # Tokenize input
    tokens = tokenize_text(input_text)
    
    # Take last sequence_length tokens
    if len(tokens) < sequence_length:
        print(f"Warning: Input has only {len(tokens)} words, need at least {sequence_length}")
        # Pad with UNK tokens if needed
        tokens = ['<UNK>'] * (sequence_length - len(tokens)) + tokens
    else:
        tokens = tokens[-sequence_length:]
    
    # Convert to indices
    sequence = [vocab.encode(word) for word in tokens]
    sequence_tensor = torch.LongTensor([sequence]).to(device)
    
    # Predict
    with torch.no_grad():
        output = model(sequence_tensor)
        
        # Apply temperature
        output = output / temperature
        
        # Get probabilities
        probabilities = torch.softmax(output, dim=1)
        
        # Get top k predictions
        top_probs, top_indices = torch.topk(probabilities, top_k, dim=1)
        
        top_probs = top_probs[0].cpu().numpy()
        top_indices = top_indices[0].cpu().numpy()
    
    # Convert indices to words
    predictions = []
    for idx, prob in zip(top_indices, top_probs):
        word = vocab.decode(idx)
        predictions.append((word, prob))
    
    return predictions, tokens


def generate_text(model, vocab, seed_text, sequence_length, device, num_words=20, temperature=1.0):
    """
    Generate text by predicting next words iteratively
    
    Args:
        model: Trained model
        vocab: Vocabulary object
        seed_text: Starting text
        sequence_length: Required sequence length
        device: CPU or GPU
        num_words: Number of words to generate
        temperature: Sampling temperature
    """
    # Tokenize seed text
    tokens = tokenize_text(seed_text)
    
    # Ensure we have enough tokens
    if len(tokens) < sequence_length:
        tokens = ['<UNK>'] * (sequence_length - len(tokens)) + tokens
    
    generated_tokens = tokens.copy()
    
    for _ in range(num_words):
        # Take last sequence_length tokens
        current_sequence = generated_tokens[-sequence_length:]
        
        # Convert to indices
        sequence = [vocab.encode(word) for word in current_sequence]
        sequence_tensor = torch.LongTensor([sequence]).to(device)
        
        # Predict next word
        with torch.no_grad():
            output = model(sequence_tensor)
            output = output / temperature
            probabilities = torch.softmax(output, dim=1)
            
            # Sample from distribution (more interesting than always taking top prediction)
            if temperature > 0:
                next_idx = torch.multinomial(probabilities, 1).item()
            else:
                next_idx = torch.argmax(probabilities, dim=1).item()
        
        # Add predicted word
        next_word = vocab.decode(next_idx)
        generated_tokens.append(next_word)
    
    return ' '.join(generated_tokens)


def interactive_mode(model, vocab, sequence_length, device):
    """Interactive prediction mode"""
    print(f"\n{'='*60}")
    print("INTERACTIVE PREDICTION MODE")
    print(f"{'='*60}")
    print(f"Enter text (at least {sequence_length} words) to predict next 5 words")
    print("Commands:")
    print("  'c' or 'C' - Continue from last prediction")
    print("  'r' or 'R' - Re-run from last input (before last prediction)")
    print("  'quit' or 'exit' - Exit")
    print(f"{'='*60}\n")
    
    last_input = None   # Store the input used for the last prediction
    last_output = None  # Store last prediction for continue
    
    while True:
        user_input = input("Input text: ").strip()
        
        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Goodbye!")
            break
        
        if not user_input:
            continue
        
        # Handle continue command
        if user_input.lower() == 'c':
            if last_output is None:
                print("⚠️ No previous prediction to continue from. Please enter text first.\n")
                continue
            # Store current output as the input for next iteration
            last_input = last_output
            user_input = last_output
            print(f"Continuing from: '{user_input}'")
        
        # Handle re-run command
        elif user_input.lower() == 'r':
            if last_input is None:
                print("⚠️ No previous input to re-run. Please enter text first.\n")
                continue
            user_input = last_input
            print(f"Re-running from: '{user_input}'")
        else:
            # Store as last input for re-run
            last_input = user_input
        
        # Predict next 5 words iteratively
        print(f"\nGenerating next 5 words from: '{user_input}'")
        generated = generate_text(
            model, vocab, user_input, sequence_length, device, 
            num_words=5, temperature=config.TEMPERATURE
        )
        
        # Store last output for continue
        last_output = generated
        
        print(f"\nPredicted sequence:\n{generated}\n")
        print("-" * 60)
        print()


def main():
    print("="*60)
    print("NEXT WORD PREDICTION - INFERENCE")
    print("="*60)
    
    # Device configuration
    if config.DEVICE == 'auto':
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    else:
        device = torch.device(config.DEVICE)
    
    print(f"\nUsing device: {device}")
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
    
    # Load model and vocabulary
    try:
        model, vocab, sequence_length = load_model_and_vocab(
            config.MODEL_SAVE_PATH, 
            config.VOCAB_SAVE_PATH, 
            device
        )
    except FileNotFoundError as e:
        print(f"\nError: {e}")
        print("\nPlease train the model first by running: python train_next_word.py")
        return
    
    # Example predictions
    print(f"\n{'='*60}")
    print("EXAMPLE PREDICTIONS")
    print(f"{'='*60}")
    
    example_texts = [
        "un robot no debe dañar",
        "las tres leyes de la",
        "isaac asimov escribió sobre",
        "la inteligencia artificial y los"
    ]
    
    for text in example_texts:
        predictions, tokens = predict_next_word(
            model, vocab, text, sequence_length, device, top_k=3
        )
        print(f"\nInput: '{' '.join(tokens)}'")
        print("Top predictions:")
        for word, prob in predictions:
            print(f"  - {word:<15} ({prob*100:.2f}%)")
    
    # Interactive mode
    print("\n")
    interactive_mode(model, vocab, sequence_length, device)


if __name__ == "__main__":
    main()
