"""
Upgrade old checkpoint to new format with optimizer state and loss history
"""
import torch
import config

def upgrade_checkpoint():
    """Upgrade old checkpoint to include optimizer_state_dict, epoch, and losses"""
    
    print("="*60)
    print("CHECKPOINT UPGRADE UTILITY")
    print("="*60)
    
    try:
        # Load old checkpoint
        checkpoint = torch.load(config.MODEL_SAVE_PATH)
        
        # Check if already upgraded
        if 'optimizer_state_dict' in checkpoint and 'epoch' in checkpoint:
            print(f"\n✓ Checkpoint is already in new format!")
            print(f"  - Has optimizer state: ✓")
            print(f"  - Has epoch info: {checkpoint['epoch']}")
            print(f"  - Has loss history: {len(checkpoint.get('train_losses', []))} epochs")
            print("\nNo upgrade needed.")
            return
        
        print(f"\n📦 Found old checkpoint: {config.MODEL_SAVE_PATH}")
        print(f"   Keys: {list(checkpoint.keys())}")
        
        # Create upgraded checkpoint
        upgraded = {
            'model_state_dict': checkpoint['model_state_dict'],
            'config': checkpoint['config'],
            'optimizer_state_dict': None,  # Will be initialized when resuming
            'epoch': 50,  # Assuming 50 epochs (update if different)
            'train_losses': [],  # No history available from old format
            'val_losses': []
        }
        
        print(f"\n🔧 Upgrading checkpoint...")
        print(f"   Adding: optimizer_state_dict (will initialize on resume)")
        print(f"   Adding: epoch = 50 (update if you trained for different amount)")
        print(f"   Adding: train_losses = [] (no history from old format)")
        print(f"   Adding: val_losses = [] (no history from old format)")
        
        # Backup old checkpoint
        backup_path = config.MODEL_SAVE_PATH + '.backup'
        torch.save(checkpoint, backup_path)
        print(f"\n💾 Backup saved: {backup_path}")
        
        # Save upgraded checkpoint
        torch.save(upgraded, config.MODEL_SAVE_PATH)
        print(f"✓ Upgraded checkpoint saved: {config.MODEL_SAVE_PATH}")
        
        print("\n" + "="*60)
        print("UPGRADE COMPLETE!")
        print("="*60)
        print("\nYou can now use resume training with:")
        print("  RESUME_TRAINING = True")
        print("  VOCAB_MODE = 'keep' or 'extend'")
        print("\nNote: Loss history will start fresh from the resume point.")
        
    except FileNotFoundError:
        print(f"\n✗ Checkpoint file not found: {config.MODEL_SAVE_PATH}")
        print("  Nothing to upgrade.")
    except Exception as e:
        print(f"\n✗ Error: {e}")


if __name__ == "__main__":
    upgrade_checkpoint()
