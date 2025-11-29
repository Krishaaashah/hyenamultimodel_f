#!/usr/bin/env python3
"""
⚡ FAST TRAINING - Optimized for quick iterations
Smaller model, smaller batches, faster training
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import os
import sys
from tqdm import tqdm
import time
import random
from transformers import GPT2TokenizerFast
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.captioner import HyenaCaptioner, VisionEncoderViT
from data.coco_dataset import CocoCaptionDataset

class FastCaptioner(nn.Module):
    """Fast training version - smaller model"""
    
    def __init__(self, tokenizer, d_model=384):  # Smaller model
        super().__init__()
        print("⚡ Creating FAST model...")
        
        # Smaller ViT encoder
        self.vit_encoder = VisionEncoderViT(pretrained=True, proj_dim=d_model)
        
        # Smaller Hyena decoder
        self.hyena_decoder = HyenaCaptioner(
            vocab_size=len(tokenizer),
            d_model=d_model,
            n_layers=4,  # Fewer layers for speed
            hyena_kernel=7,  # Smaller kernel
            pad_token_id=tokenizer.pad_token_id
        )
        
        print("✅ FAST model ready")
    
    def forward(self, images, input_ids):
        img_features = self.vit_encoder(images)
        logits = self.hyena_decoder(img_features, input_ids)
        return logits
    
    def generate(self, images, tokenizer, max_len=20, device="cuda", temperature=0.3):
        self.eval()
        with torch.no_grad():
            img_features = self.vit_encoder(images)
            return self.hyena_decoder.generate(
                img_features, tokenizer, max_len, device, temperature
            )

def main():
    print("⚡ FAST TRAINING - Quick Results")
    print("=" * 40)
    print("Goal: Fast iterations, immediate feedback")
    print("=" * 40)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name()}")
        torch.cuda.empty_cache()
    
    # Tokenizer
    print("📝 Loading tokenizer...")
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    # Fast model
    print("🚀 Creating FAST model...")
    model = FastCaptioner(tokenizer=tokenizer, d_model=384)
    model.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Trainable parameters: {total_params:,}")
    
    # FAST training config
    config = {
        'batch_size': 8,  # Much smaller
        'learning_rate': 5e-4,  # Higher LR
        'epochs': 3,  # Fewer epochs
        'dataset_size': 10000,  # Much smaller dataset
        'eval_every': 500,
        'gradient_clip': 1.0,
        'weight_decay': 0.01,
        'accumulation_steps': 1  # No accumulation
    }
    
    print(f"\n⚡ FAST Configuration:")
    print(f"  Training samples: {config['dataset_size']:,}")
    print(f"  Batch size: {config['batch_size']}")
    print(f"  Quick epochs: {config['epochs']}")
    print(f"  Goal: See training work FAST")
    
    # Load small dataset
    print("\n📊 Loading SMALL dataset...")
    
    train_dataset = CocoCaptionDataset(
        img_root='data/coco/train2017',
        ann_file='data/coco/annotations/captions_train2017.json',
        tokenizer=tokenizer,
        max_len=50  # Shorter sequences
    )
    
    # Use only a small subset
    train_indices = random.sample(range(len(train_dataset)), min(config['dataset_size'], len(train_dataset)))
    train_subset = Subset(train_dataset, train_indices)
    
    print(f"✅ Training samples: {len(train_subset):,}")
    
    # Fast data loader
    train_loader = DataLoader(
        train_subset,
        batch_size=config['batch_size'],
        shuffle=True,
        num_workers=0,  # No multiprocessing
        pin_memory=False,  # Simpler
        drop_last=True
    )
    
    print(f"✅ Batches per epoch: {len(train_loader)}")
    
    # Optimizer
    optimizer = optim.Adam(  # Simple Adam
        model.parameters(),
        lr=config['learning_rate'],
        weight_decay=config['weight_decay']
    )
    
    # Simple scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=500, gamma=0.9)
    
    # Loss
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    
    print(f"\n⚡ Starting FAST training...")
    print("=" * 40)
    
    # Training state
    global_step = 0
    start_time = time.time()
    
    # Training loop
    for epoch in range(config['epochs']):
        print(f"\n🔄 Epoch {epoch+1}/{config['epochs']}")
        
        epoch_loss = 0
        epoch_steps = 0
        successful_batches = 0
        
        progress_bar = tqdm(
            train_loader,
            desc=f"FAST Epoch {epoch+1}",
            unit="batch"
        )
        
        for batch_idx, batch in enumerate(progress_bar):
            try:
                images, input_ids, _ = batch
                images = images.to(device, non_blocking=True)
                input_ids = input_ids.to(device, non_blocking=True)
                
                # Forward pass
                logits = model(images, input_ids[:, :-1])
                targets = input_ids[:, 1:]
                
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1)
                )
                
                # Backward pass
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), config['gradient_clip'])
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad()
                
                # Update stats
                epoch_loss += loss.item()
                epoch_steps += 1
                global_step += 1
                successful_batches += 1
                
                # Update progress
                progress_bar.set_postfix({
                    'Loss': f"{loss.item():.4f}",
                    'Avg': f"{epoch_loss/epoch_steps:.4f}",
                    'LR': f"{scheduler.get_last_lr()[0]:.1e}",
                    'Success': f"{successful_batches}/{batch_idx+1}"
                })
                
                # Quick generation test
                if global_step % 100 == 0:
                    print(f"\n🧪 Quick test at step {global_step}...")
                    model.eval()
                    with torch.no_grad():
                        test_img = images[:1]
                        generated = model.generate(test_img, tokenizer, max_len=15, device=device)
                        caption = tokenizer.decode(generated[0], skip_special_tokens=True)
                        print(f"Generated: '{caption}'")
                    model.train()
                
                # Save checkpoint
                if global_step % config['eval_every'] == 0:
                    checkpoint = {
                        'model_state_dict': model.state_dict(),
                        'step': global_step,
                        'loss': epoch_loss / epoch_steps,
                        'config': config
                    }
                    torch.save(checkpoint, f'fast_checkpoint_step_{global_step}.pt')
                    print(f"\n💾 Saved fast checkpoint at step {global_step}")
                
            except Exception as e:
                print(f"\n⚠️ Batch {batch_idx} error: {e}")
                optimizer.zero_grad()
                continue
        
        # Epoch summary
        if epoch_steps > 0:
            avg_epoch_loss = epoch_loss / epoch_steps
            success_rate = successful_batches / len(train_loader) * 100
            elapsed = time.time() - start_time
            
            print(f"\n📊 Fast Epoch {epoch+1} Summary:")
            print(f"  Average Loss: {avg_epoch_loss:.4f}")
            print(f"  Success Rate: {success_rate:.1f}%")
            print(f"  Time: {elapsed/60:.1f} minutes")
            
            # Save epoch checkpoint
            torch.save({
                'model_state_dict': model.state_dict(),
                'epoch': epoch + 1,
                'loss': avg_epoch_loss,
                'step': global_step,
                'config': config
            }, f'fast_epoch_{epoch+1}.pt')
    
    # Final results
    print("\n🎉 FAST Training Completed!")
    total_time = time.time() - start_time
    print(f"Total time: {total_time/60:.1f} minutes")
    print(f"Final model saved as 'fast_epoch_{config['epochs']}.pt'")
    print(f"⚡ Training WORKS! Now scale up for better results.")

if __name__ == "__main__":
    torch.manual_seed(42)
    random.seed(42)
    
    try:
        main()
    except KeyboardInterrupt:
        print("\n🛑 Fast training interrupted")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()