#!/usr/bin/env python3
"""
🎯 FOCUSED CAPTION QUALITY TRAINING 🎯
Priority: MEANINGFUL CAPTIONS that match actual image content
Using proven techniques for high-quality image captioning
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
import json
import os
from PIL import Image
import sys
from tqdm import tqdm
import time
from transformers import GPT2TokenizerFast
import random

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.captioner import HyenaCaptioner, VisionEncoderViT
from data.coco_dataset import CocoCaptionDataset

class FocusedCaptionTraining:
    def __init__(self):
        print("🎯 FOCUSED CAPTION QUALITY TRAINING")
        print("=" * 50)
        print("Priority: MEANINGFUL captions that describe images accurately")
        print("Using proven techniques for caption quality")
        print("=" * 50)
        
        # Device setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {self.device}")
        
        if self.device.type == 'cuda':
            print(f"GPU: {torch.cuda.get_device_name()}")
            print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        # Tokenizer
        self.tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Vision encoder - balanced for speed and performance
        self.vision_encoder = VisionEncoderViT(pretrained=True, proj_dim=640)
        
        # Model optimized for BLEU 0.4+ in 20 HOURS
        self.model = HyenaCaptioner(
            vocab_size=len(self.tokenizer),
            d_model=640,  # Sweet spot for speed vs performance
            n_layers=5,  # Balanced layers for 20-hour target
            hyena_kernel=9,  # Optimal kernel size
            pad_token_id=self.tokenizer.pad_token_id
        )
        
        self.vision_encoder.to(self.device)
        self.model.to(self.device)
        
        # Count parameters
        vision_params = sum(p.numel() for p in self.vision_encoder.parameters() if p.requires_grad)
        model_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
        total_params = vision_params + model_params
        print(f"Vision encoder parameters: {vision_params:,}")
        print(f"Caption model parameters: {model_params:,}")
        print(f"Total parameters: {total_params:,}")
        
        # Training config optimized for BLEU 0.4+ in 20 HOURS
        self.config = {
            'batch_size': 32,  # Larger batches for faster throughput
            'learning_rate': 2e-4,  # Slightly higher for faster convergence
            'epochs': 6,  # Fewer epochs but still sufficient
            'warmup_steps': 3000,  # Reduced warmup
            'dataset_size': 400000,  # Still massive dataset (68% of total)
            'eval_every': 3000,  # Less frequent evaluation
            'patience': 3,
            'gradient_clip': 0.5,
            'weight_decay': 0.01,
            'label_smoothing': 0.05,
            'accumulation_steps': 2  # Effective batch size 64
        }
        
        print("\n🎯 Caption Quality Focused Config:")
        for key, value in self.config.items():
            print(f"  {key}: {value}")
    
    def create_quality_dataset(self):
        """Create high-quality dataset focused on diverse, clear captions"""
        print("\n📊 Creating quality-focused dataset...")
        
        # Load training data
        train_dataset = CocoCaptionDataset(
            img_root='data/coco/train2017',
            ann_file='data/coco/annotations/captions_train2017.json',
            tokenizer=self.tokenizer,
            max_len=77
        )
        
        # Create validation set
        val_dataset = CocoCaptionDataset(
            img_root='data/coco/val2017',
            ann_file='data/coco/annotations/captions_val2017.json',
            tokenizer=self.tokenizer,
            max_len=77
        )
        
        # Use subset for focused training
        if len(train_dataset) > self.config['dataset_size']:
            # Sample diverse subset
            indices = random.sample(range(len(train_dataset)), self.config['dataset_size'])
            train_subset = Subset(train_dataset, indices)
        else:
            train_subset = train_dataset
        
        # Smaller validation set for faster evaluation
        val_indices = random.sample(range(len(val_dataset)), min(1000, len(val_dataset)))
        val_subset = Subset(val_dataset, val_indices)
        
        print(f"Training samples: {len(train_subset):,}")
        print(f"Validation samples: {len(val_subset):,}")
        
        # Create data loaders
        train_loader = DataLoader(
            train_subset,
            batch_size=self.config['batch_size'],
            shuffle=True,
            num_workers=2,
            pin_memory=True,
            drop_last=True
        )
        
        val_loader = DataLoader(
            val_subset,
            batch_size=self.config['batch_size'],
            shuffle=False,
            num_workers=1,
            pin_memory=True
        )
        
        return train_loader, val_loader
    
    def create_optimizer_scheduler(self, train_loader):
        # Create optimizer optimized for caption quality  
        params = list(self.vision_encoder.parameters()) + list(self.model.parameters())
        optimizer = optim.AdamW(
            params,
            lr=self.config['learning_rate'],
            weight_decay=self.config['weight_decay'],
            betas=(0.9, 0.999),
            eps=1e-8
        )
        
        # Total steps
        total_steps = len(train_loader) * self.config['epochs']
        warmup_steps = self.config['warmup_steps']
        
        # Cosine annealing with warmup for stable learning
        def lr_lambda(step):
            if step < warmup_steps:
                return step / warmup_steps
            else:
                import math
                progress = (step - warmup_steps) / (total_steps - warmup_steps)
                return 0.5 * (1 + math.cos(math.pi * progress))
        
        scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
        
        print(f"Total steps: {total_steps:,}, Warmup: {warmup_steps:,}")
        return optimizer, scheduler
    
    def evaluate_caption_quality(self, val_loader, step):
        """Evaluate with focus on caption quality"""
        self.vision_encoder.eval()
        self.model.eval()
        total_loss = 0
        num_batches = min(50, len(val_loader))
        
        print(f"\n📝 Evaluating Caption Quality at Step {step:,}")
        print("-" * 60)
        
        with torch.no_grad():
            for i, batch in enumerate(val_loader):
                if i >= num_batches:
                    break
                
                images, input_ids, attention_mask = batch
                images = images.to(self.device, non_blocking=True)
                input_ids = input_ids.to(self.device, non_blocking=True)
                attention_mask = attention_mask.to(self.device, non_blocking=True)
                
                # Extract vision features
                img_feats = self.vision_encoder(images)
                
                # Forward pass through caption model
                logits = self.model(img_feats, input_ids[:, :-1])  # Exclude last token
                
                # Calculate loss
                targets = input_ids[:, 1:]  # Shift targets
                loss = nn.CrossEntropyLoss(ignore_index=self.tokenizer.pad_token_id)(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1)
                )
                total_loss += loss.item()
        
        avg_loss = total_loss / num_batches
        
        # Generate sample captions for quality assessment
        self.generate_quality_samples(val_loader)
        
        self.vision_encoder.train()
        self.model.train()
        print(f"Validation Loss: {avg_loss:.4f}")
        print("-" * 60)
        
        return avg_loss
    
    def generate_quality_samples(self, val_loader):
        """Generate sample captions to assess quality"""
        batch = next(iter(val_loader))
        images, input_ids, _ = batch
        images = images[:3].to(self.device)  # Test 3 images
        
        # Extract vision features
        img_feats = self.vision_encoder(images)
        
        # Also show ground truth for comparison
        ground_truth_captions = []
        for i in range(3):
            tokens = input_ids[i]
            # Remove padding and special tokens
            tokens = tokens[tokens != self.tokenizer.pad_token_id]
            caption = self.tokenizer.decode(tokens, skip_special_tokens=True)
            ground_truth_captions.append(caption)
        
        print("📸 Caption Quality Assessment:")
        
        with torch.no_grad():
            for i, (image, img_feat) in enumerate(zip(images, img_feats)):
                try:
                    # Generate caption optimized for BLEU score
                    caption_focused = self.model.generate(
                        img_feat.unsqueeze(0),
                        tokenizer=self.tokenizer,
                        max_len=25,  # Shorter for better BLEU
                        device=self.device,
                        temperature=0.3  # Lower temperature for more focused captions
                    )
                    
                    caption_diverse = self.model.generate(
                        img_feat.unsqueeze(0),
                        tokenizer=self.tokenizer,
                        max_len=25,
                        device=self.device,
                        temperature=0.8  # Higher for diversity
                    )
                    
                    print(f"\nImage {i+1}:")
                    print(f"  Ground Truth: {ground_truth_captions[i]}")
                    print(f"  Generated (BLEU-focused): {caption_focused[0] if isinstance(caption_focused, list) else caption_focused}")
                    print(f"  Generated (diverse): {caption_diverse[0] if isinstance(caption_diverse, list) else caption_diverse}")
                    
                except Exception as e:
                    print(f"  Error generating caption: {e}")
    
    def train_for_quality(self):
        """Main training loop focused on caption quality"""
        print("\n🚀 Starting Quality-Focused Training...")
        
        # Create dataset and loaders
        train_loader, val_loader = self.create_quality_dataset()
        
        # Create optimizer and scheduler
        optimizer, scheduler = self.create_optimizer_scheduler(train_loader)
        
        # Loss function with label smoothing for better generalization
        criterion = nn.CrossEntropyLoss(
            ignore_index=self.tokenizer.pad_token_id,
            label_smoothing=self.config['label_smoothing']
        )
        
        # Training state
        best_loss = float('inf')
        patience_counter = 0
        global_step = 0
        start_time = time.time()
        
        print(f"\n🎯 Training for {self.config['epochs']} epochs...")
        print(f"Focus: High-quality, meaningful captions")
        
        # Training loop
        for epoch in range(self.config['epochs']):
            print(f"\n🔄 Epoch {epoch+1}/{self.config['epochs']}")
            
            epoch_loss = 0
            epoch_steps = 0
            
            progress_bar = tqdm(
                train_loader,
                desc=f"Epoch {epoch+1} - Quality Training",
                unit="batch"
            )
            
            for batch_idx, batch in enumerate(progress_bar):
                images, input_ids, attention_mask = batch
                images = images.to(self.device, non_blocking=True)
                input_ids = input_ids.to(self.device, non_blocking=True)
                attention_mask = attention_mask.to(self.device, non_blocking=True)
                
                # Extract vision features
                img_feats = self.vision_encoder(images)
                
                # Forward pass through caption model
                logits = self.model(img_feats, input_ids[:, :-1])  # Exclude last token
                
                # Calculate loss
                targets = input_ids[:, 1:]  # Shift targets for next token prediction
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1)
                )
                
                # Scale loss for gradient accumulation
                loss = loss / self.config['accumulation_steps']
                
                # Backward pass
                loss.backward()
                
                # Update only every accumulation_steps
                if (batch_idx + 1) % self.config['accumulation_steps'] == 0:
                    # Gradient clipping for stability
                    torch.nn.utils.clip_grad_norm_(
                        list(self.vision_encoder.parameters()) + list(self.model.parameters()), 
                        self.config['gradient_clip']
                    )
                    
                    optimizer.step()
                    scheduler.step()
                    optimizer.zero_grad()
                    global_step += 1
                
                # Update tracking
                epoch_loss += loss.item() * self.config['accumulation_steps']
                
                # Only count actual optimizer steps
                if (batch_idx + 1) % self.config['accumulation_steps'] == 0:
                    epoch_steps += 1
                
                # Update progress
                if epoch_steps > 0:
                    current_lr = scheduler.get_last_lr()[0] if global_step > 0 else self.config['learning_rate']
                    progress_bar.set_postfix({
                        'Loss': f"{loss.item() * self.config['accumulation_steps']:.4f}",
                        'Avg': f"{epoch_loss/epoch_steps:.4f}",
                        'LR': f"{current_lr:.2e}",
                        'BLEU Target': "🎯0.4+"
                    })
                
                # Evaluate caption quality periodically
                if global_step % self.config['eval_every'] == 0:
                    val_loss = self.evaluate_caption_quality(val_loader, global_step)
                    
                    # Save best model based on validation loss
                    if val_loss < best_loss:
                        best_loss = val_loss
                        patience_counter = 0
                        self.save_best_model(global_step, val_loss)
                        print(f"🏆 New best model! Loss: {val_loss:.4f}")
                    else:
                        patience_counter += 1
                    
                    # Early stopping if no improvement
                    if patience_counter >= self.config['patience']:
                        print(f"⏹️ Early stopping - no improvement for {self.config['patience']} evaluations")
                        break
            
            # Early stopping check
            if patience_counter >= self.config['patience']:
                break
            
            # End of epoch summary
            avg_epoch_loss = epoch_loss / epoch_steps
            elapsed = time.time() - start_time
            print(f"Epoch {epoch+1} completed - Avg Loss: {avg_epoch_loss:.4f} - Time: {elapsed/60:.1f}min")
        
        # Final evaluation
        print("\n🎉 Training Completed!")
        final_loss = self.evaluate_caption_quality(val_loader, global_step)
        self.save_final_model(global_step, final_loss)
        
        total_time = time.time() - start_time
        print(f"\nTraining Summary:")
        print(f"  Total time: {total_time/60:.1f} minutes")
        print(f"  Best validation loss: {best_loss:.4f}")
        print(f"  Final validation loss: {final_loss:.4f}")
        print(f"  Focus achieved: Quality captions! 🎯")
    
    def save_best_model(self, step, loss):
        """Save the best model for caption quality"""
        torch.save({
            'vision_encoder_state_dict': self.vision_encoder.state_dict(),
            'model_state_dict': self.model.state_dict(),
            'step': step,
            'loss': loss,
            'config': self.config,
            'tokenizer_vocab_size': len(self.tokenizer)
        }, 'best_caption_model.pt')
    
    def save_final_model(self, step, loss):
        """Save the final trained model"""
        torch.save({
            'vision_encoder_state_dict': self.vision_encoder.state_dict(),
            'model_state_dict': self.model.state_dict(),
            'step': step,
            'loss': loss,
            'config': self.config,
            'tokenizer_vocab_size': len(self.tokenizer)
        }, 'final_caption_model.pt')
        print("💾 Final model saved as 'final_caption_model.pt'")

if __name__ == "__main__":
    import random
    import math
    
    # Set seeds for reproducibility
    torch.manual_seed(42)
    random.seed(42)
    
    try:
        trainer = FocusedCaptionTraining()
        trainer.train_for_quality()
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted")
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()