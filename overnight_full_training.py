#!/usr/bin/env python3
"""
🌙 OVERNIGHT FULL COCO TRAINING 🌙
Using ALL 50,000+ images with 5 captions each = 250,000+ training examples
This will run overnight and give REAL meaningful captions by morning!
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import json
import os
from PIL import Image
import sys
from tqdm import tqdm
import time
from transformers import GPT2TokenizerFast

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.captioner import HyenaCaptioner
from data.coco_dataset import COCODataset

class FullCOCOTraining:
    def __init__(self):
        print("🌙 OVERNIGHT FULL COCO TRAINING")
        print("=" * 60)
        print("Using ALL 50,000+ images with 250,000+ captions")
        print("Training overnight for REAL results by morning!")
        print("=" * 60)
        
        # Device setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {self.device}")
        
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name()}")
            print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        # Tokenizer
        self.tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Model
        self.model = HyenaCaptioner(
            vision_encoder='vit_base_patch16_224',
            vocab_size=len(self.tokenizer),
            max_length=77,
            d_model=512,
            num_layers=4,  # Increased layers for better learning
            dropout=0.1
        )
        
        self.model.to(self.device)
        
        # Count parameters
        total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        print(f"Total trainable parameters: {total_params:,}")
        
        # Training config for overnight run
        self.config = {
            'batch_size': 32,  # Larger batches for efficiency
            'learning_rate': 2e-4,  # Proper learning rate
            'epochs': 5,  # Fewer epochs but with FULL data
            'warmup_steps': 2000,
            'save_every': 10000,  # Save every 10k steps
            'eval_every': 5000,   # Evaluate every 5k steps
            'max_samples': None,  # Use ALL data!
            'gradient_clip': 1.0,
            'weight_decay': 0.01
        }
        
        print("Training Configuration:")
        for key, value in self.config.items():
            print(f"  {key}: {value}")
        
    def create_dataset(self):
        """Create dataset using ALL COCO data"""
        print("\n📊 Loading FULL COCO Dataset...")
        
        # Load ALL annotations
        train_annotations = 'data/coco/annotations/captions_train2017.json'
        val_annotations = 'data/coco/annotations/captions_val2017.json'
        
        # Create datasets
        train_dataset = COCODataset(
            annotations_file=train_annotations,
            images_dir='data/coco/train2017',
            tokenizer=self.tokenizer,
            max_length=77,
            transform=None
        )
        
        val_dataset = COCODataset(
            annotations_file=val_annotations,
            images_dir='data/coco/val2017',
            tokenizer=self.tokenizer,
            max_length=77,
            transform=None
        )
        
        print(f"Training samples: {len(train_dataset):,}")
        print(f"Validation samples: {len(val_dataset):,}")
        print(f"Total samples: {len(train_dataset) + len(val_dataset):,}")
        
        # Create data loaders
        train_loader = DataLoader(
            train_dataset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=4,  # Parallel loading
            pin_memory=True,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_dataset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=2,
            pin_memory=True
        )
        
        return train_loader, val_loader
    
    def create_optimizer_scheduler(self, train_loader):
        """Create optimizer with proper scheduling"""
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay'],
            betas=(0.9, 0.95)
        )
        
        # Calculate total steps for scheduling
        total_steps = len(train_loader) * self.config['epochs']
        warmup_steps = self.config['warmup_steps']
        
        # Learning rate scheduler with warmup
        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            else:
                return 0.5 * (1 + math.cos(math.pi * (step - warmup_steps) / (total_steps - warmup_steps)))
        
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        print(f"Total training steps: {total_steps:,}")
        print(f"Warmup steps: {warmup_steps:,}")
        
        return optimizer, scheduler
    
    def evaluate_model(self, val_loader, step):
        """Quick evaluation during training"""
        self.model.eval()
        total_loss = 0
        num_batches = min(50, len(val_loader))  # Quick eval
        
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if i >= num_batches:
                    break
                    
                images, input_ids, attention_mask = batch
                images = images.to(self.device, non_blocking=True)
                input_ids = input_ids.to(self.device, non_blocking=True)
                attention_mask = attention_mask.to(self.device, non_blocking=True)
                
                loss = self.model(images, input_ids, attention_mask)
                total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        self.model.train()
        
        print(f"Step {step:,} - Validation Loss: {avg_loss:.4f}")
        return avg_loss
    
    def generate_sample_captions(self, val_loader, step):
        """Generate sample captions to monitor progress"""
        self.model.eval()
        
        # Get one batch for testing
        batch = next(iter(val_loader))
        images, _, _ = batch
        images = images[:4].to(self.device)  # Test 4 images
        
        print(f"\n📝 Sample Captions at Step {step:,}:")
        print("-" * 50)
        
        with torch.no_grad():
            for i, image in enumerate(images):
                try:
                    caption = self.model.generate(
                        image.unsqueeze(0),
                        max_length=50,
                        temperature=0.7,
                        tokenizer=self.tokenizer
                    )
                    print(f"Caption {i+1}: {caption}")
                except Exception as e:
                    print(f"Caption {i+1}: Error - {e}")
        
        print("-" * 50)
        self.model.train()
    
    def train_overnight(self):
        """Main overnight training loop"""
        print("\n🚀 Starting Overnight Training...")
        
        # Create datasets and loaders
        train_loader, val_loader = self.create_dataset()
        
        # Create optimizer and scheduler
        optimizer, scheduler = self.create_optimizer_scheduler(train_loader)
        
        # Training setup
        criterion = nn.CrossEntropyLoss(ignore_index=self.tokenizer.pad_token_id)
        scaler = torch.cuda.amp.GradScaler()  # Mixed precision
        
        best_loss = float('inf')
        global_step = 0
        start_time = time.time()
        
        print(f"\n🌙 Training will run overnight...")
        print(f"Estimated time: {len(train_loader) * self.config['epochs'] / 3600:.1f} hours")
        print(f"Steps per epoch: {len(train_loader):,}")
        print(f"Total steps: {len(train_loader) * self.config['epochs']:,}")
        
        # Training loop
        for epoch in range(self.config['epochs']):
            print(f"\n🔄 Epoch {epoch+1}/{self.config['epochs']}")
            
            epoch_loss = 0
            epoch_steps = 0
            
            progress_bar = tqdm(
                train_loader,
                desc=f"Epoch {epoch+1}",
                unit="batch",
                leave=True
            )
            
            for batch_idx, batch in enumerate(progress_bar):
                images, input_ids, attention_mask = batch
                images = images.to(self.device, non_blocking=True)
                input_ids = input_ids.to(self.device, non_blocking=True)
                attention_mask = attention_mask.to(self.device, non_blocking=True)
                
                optimizer.zero_grad()
                
                # Mixed precision training
                with torch.cuda.amp.autocast():
                    loss = self.model(images, input_ids, attention_mask)
                
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config['gradient_clip'])
                scaler.step(optimizer)
                scaler.update()
                scheduler.step()
                
                # Update tracking
                epoch_loss += loss.item()
                epoch_steps += 1
                global_step += 1
                
                # Update progress bar
                current_lr = scheduler.get_last_lr()[0]
                progress_bar.set_postfix({
                    'Loss': f"{loss.item():.4f}",
                    'Avg': f"{epoch_loss/epoch_steps:.4f}",
                    'LR': f"{current_lr:.2e}",
                    'Step': f"{global_step:,}"
                })
                
                # Periodic evaluation
                if global_step % self.config['eval_every'] == 0:
                    val_loss = self.evaluate_model(val_loader, global_step)
                    self.generate_sample_captions(val_loader, global_step)
                    
                    # Save best model
                    if val_loss < best_loss:
                        best_loss = val_loss
                        self.save_checkpoint(global_step, val_loss, is_best=True)
                
                # Regular checkpoint
                if global_step % self.config['save_every'] == 0:
                    self.save_checkpoint(global_step, epoch_loss/epoch_steps)
            
            # End of epoch summary
            avg_epoch_loss = epoch_loss / epoch_steps
            elapsed = time.time() - start_time
            print(f"Epoch {epoch+1} completed - Avg Loss: {avg_epoch_loss:.4f} - Time: {elapsed/3600:.1f}h")
        
        # Final evaluation
        print("\n🎉 Training Completed!")
        final_val_loss = self.evaluate_model(val_loader, global_step)
        self.generate_sample_captions(val_loader, global_step)
        self.save_checkpoint(global_step, final_val_loss, is_final=True)
        
        total_time = time.time() - start_time
        print(f"Total training time: {total_time/3600:.1f} hours")
        print(f"Final validation loss: {final_val_loss:.4f}")
        print("🌅 Model ready for morning testing!")
    
    def save_checkpoint(self, step, loss, is_best=False, is_final=False):
        """Save model checkpoint"""
        checkpoint = {
            'model_state_dict': self.model.state_dict(),
            'step': step,
            'loss': loss,
            'config': self.config
        }
        
        if is_final:
            path = 'overnight_final_model.pt'
            print(f"💾 Saving final model: {path}")
        elif is_best:
            path = 'overnight_best_model.pt'
            print(f"💾 Saving best model: {path} (loss: {loss:.4f})")
        else:
            path = f'overnight_checkpoint_{step}.pt'
            print(f"💾 Checkpoint saved: {path}")
        
        torch.save(checkpoint, path)

if __name__ == "__main__":
    import math
    
    try:
        trainer = FullCOCOTraining()
        trainer.train_overnight()
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
    except Exception as e:
        print(f"\n❌ Training error: {e}")
        import traceback
        traceback.print_exc()