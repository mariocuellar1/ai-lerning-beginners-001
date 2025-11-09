"""
Test script to verify resume training functionality
"""
import torch
import pickle
import config

def check_checkpoint():
    """Check if checkpoint files exist and show their contents"""
    
    print("="*60)
    print("CHECKPOINT FILE STATUS")
    print("="*60)
    
    # Check model file
    try:
        checkpoint = torch.load(config.MODEL_SAVE_PATH)
        print(f"\n✓ Model file found: {config.MODEL_SAVE_PATH}")
        print(f"  - Contains keys: {list(checkpoint.keys())}")
        
        if 'epoch' in checkpoint:
            print(f"  - Last epoch: {checkpoint['epoch']}")
        
        if 'train_losses' in checkpoint:
            print(f"  - Training history: {len(checkpoint['train_losses'])} epochs")
            print(f"  - Last train loss: {checkpoint['train_losses'][-1]:.4f}")
        
        if 'val_losses' in checkpoint:
            print(f"  - Last val loss: {checkpoint['val_losses'][-1]:.4f}")
        
        if 'config' in checkpoint:
            model_config = checkpoint['config']
            print(f"  - Vocab size: {model_config.get('vocab_size', 'N/A')}")
            print(f"  - Embedding dim: {model_config.get('embedding_dim', 'N/A')}")
            print(f"  - Hidden dim: {model_config.get('hidden_dim', 'N/A')}")
            print(f"  - Num layers: {model_config.get('num_layers', 'N/A')}")
        
        if 'optimizer_state_dict' in checkpoint:
            print(f"  - Optimizer state: ✓ Saved")
        else:
            print(f"  - Optimizer state: ✗ Not saved (old checkpoint format)")
            
    except FileNotFoundError:
        print(f"\n✗ Model file not found: {config.MODEL_SAVE_PATH}")
        print("  You need to train a model first before resuming.")
    except Exception as e:
        print(f"\n✗ Error loading model: {e}")
    
    # Check vocabulary file
    try:
        with open(config.VOCAB_SAVE_PATH, 'rb') as f:
            vocab = pickle.load(f)
        print(f"\n✓ Vocabulary file found: {config.VOCAB_SAVE_PATH}")
        print(f"  - Vocabulary size: {len(vocab)}")
        print(f"  - Sample words: {list(vocab.word_to_idx.keys())[:10]}")
    except FileNotFoundError:
        print(f"\n✗ Vocabulary file not found: {config.VOCAB_SAVE_PATH}")
    except Exception as e:
        print(f"\n✗ Error loading vocabulary: {e}")
    
    print("\n" + "="*60)
    print("CURRENT CONFIG.PY SETTINGS")
    print("="*60)
    print(f"RESUME_TRAINING: {config.RESUME_TRAINING}")
    print(f"DATA_FILES: {config.DATA_FILES}")
    print(f"VOCAB_MODE: {config.VOCAB_MODE}")
    print(f"EPOCHS: {config.EPOCHS}")
    print(f"RESUME_EPOCHS: {config.RESUME_EPOCHS}")
    
    print("\n" + "="*60)
    print("RESUME RECOMMENDATIONS")
    print("="*60)
    
    try:
        checkpoint = torch.load(config.MODEL_SAVE_PATH)
        
        if 'optimizer_state_dict' in checkpoint:
            print("\n✓ Checkpoint is compatible with resume training!")
            print("\nTo resume training:")
            print("  1. Set RESUME_TRAINING = True in config.py")
            print("  2. Set VOCAB_MODE = 'keep' (same data) or 'extend' (new data)")
            print("  3. Set RESUME_EPOCHS to desired number of additional epochs")
            print("  4. Run: python train_next_word.py")
        else:
            print("\n⚠ Old checkpoint format detected!")
            print("  This checkpoint was saved before optimizer state was implemented.")
            print("  Resume will work but optimizer will be reset.")
            print("\n  Recommendation: Train a new model to get full resume capability.")
            
    except FileNotFoundError:
        print("\n⚠ No checkpoint found.")
        print("  Train a model first with: python train_next_word.py")


if __name__ == "__main__":
    check_checkpoint()
