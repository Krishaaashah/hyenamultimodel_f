#!/usr/bin/env python3
"""
🔍 MODEL CHECKPOINT INSPECTOR
Check what's actually saved in the premium model
"""

import torch
import sys
import os

def inspect_checkpoint():
    """Inspect the premium model checkpoint"""
    checkpoint_path = 'premium_best_model.pt'
    
    if not os.path.exists(checkpoint_path):
        print("❌ premium_best_model.pt not found!")
        return
    
    print("🔍 INSPECTING PREMIUM MODEL CHECKPOINT")
    print("=" * 50)
    
    try:
        checkpoint = torch.load(checkpoint_path, map_location='cpu')
        
        print("📊 Checkpoint keys:")
        for key in checkpoint.keys():
            print(f"  ✓ {key}")
        
        if 'model_state_dict' in checkpoint:
            print("\n🧠 Model state dict keys:")
            state_dict = checkpoint['model_state_dict']
            
            # Group by component
            vit_keys = [k for k in state_dict.keys() if 'vit_encoder' in k]
            hyena_keys = [k for k in state_dict.keys() if 'hyena_decoder' in k]
            quality_keys = [k for k in state_dict.keys() if 'quality_enhancer' in k]
            
            print(f"\n📸 ViT Encoder keys ({len(vit_keys)}):")
            for key in vit_keys[:5]:  # Show first 5
                print(f"  ✓ {key}")
            if len(vit_keys) > 5:
                print(f"  ... and {len(vit_keys) - 5} more")
            
            print(f"\n🐆 Hyena Decoder keys ({len(hyena_keys)}):")
            for key in hyena_keys[:5]:
                print(f"  ✓ {key}")
            if len(hyena_keys) > 5:
                print(f"  ... and {len(hyena_keys) - 5} more")
                
            print(f"\n⭐ Quality Enhancer keys ({len(quality_keys)}):")
            for key in quality_keys:
                print(f"  ✓ {key}")
        
        # Check config
        if 'config' in checkpoint:
            print(f"\n⚙️ Training config:")
            config = checkpoint['config']
            for key, value in config.items():
                print(f"  {key}: {value}")
        
        # Check metadata
        if 'loss' in checkpoint:
            print(f"\n📈 Training metrics:")
            print(f"  Best loss: {checkpoint['loss']:.4f}")
            print(f"  Epoch: {checkpoint.get('epoch', 'unknown')}")
            print(f"  Step: {checkpoint.get('step', 'unknown')}")
            print(f"  Hours elapsed: {checkpoint.get('hours_elapsed', 'unknown')}")
        
        print("\n✅ Checkpoint inspection complete!")
        
    except Exception as e:
        print(f"❌ Error loading checkpoint: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    inspect_checkpoint()