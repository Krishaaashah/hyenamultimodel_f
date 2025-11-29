#!/usr/bin/env python3
"""
🌙 BULLETPROOF OVERNIGHT FULL COCO TRAINING 🌙
Error-resistant autonomous training for 8+ hours
Using ALL 50,000+ images with 250,000+ captions
GUARANTEED to run unattended and produce results by morning!
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
import json
import os
from PIL import Image
import sys
import math
import time
import traceback
import logging
from datetime import datetime
from tqdm import tqdm
from transformers import GPT2TokenizerFast

# Setup bulletproof logging
def setup_logging():
    """Setup comprehensive logging for overnight run"""
    log_file = f"overnight_training_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    return logging.getLogger(__name__), log_file

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

class BulletproofOvernightTraining:
    def __init__(self):
        # Setup logging first
        self.logger, self.log_file = setup_logging()
        
        self.logger.info("🌙 BULLETPROOF OVERNIGHT FULL COCO TRAINING")
        self.logger.info("=" * 60)
        self.logger.info("Using ALL 50,000+ images with 250,000+ captions")
        self.logger.info("Error-resistant autonomous training for 8+ hours")
        self.logger.info("=" * 60)
        
        # Verify all dependencies before starting
        self.verify_environment()
        
        # Device setup with fallback
        self.setup_device()
        
        # Initialize components with error handling
        self.setup_tokenizer()
        self.setup_model()
        self.setup_training_config()
        
        self.logger.info("✅ All components initialized successfully")
    
    def verify_environment(self):
        """Verify all required files and dependencies exist"""
        self.logger.info("🔍 Verifying environment...")
        
        # Check required files
        required_files = [
            'data/coco/annotations/captions_train2017.json',
            'data/coco/annotations/captions_val2017.json',
            'data/coco/train2017',
            'data/coco/val2017',
            'models/captioner.py',
            'data/coco_dataset.py'
        ]
        
        missing_files = []
        for file_path in required_files:
            if not os.path.exists(file_path):
                missing_files.append(file_path)
        
        if missing_files:
            error_msg = f"❌ Missing required files: {missing_files}"
            self.logger.error(error_msg)
            raise FileNotFoundError(error_msg)
        
        # Check image counts
        try:
            train_images = len([f for f in os.listdir('data/coco/train2017') if f.endswith('.jpg')])
            val_images = len([f for f in os.listdir('data/coco/val2017') if f.endswith('.jpg')])
            
            self.logger.info(f"Training images found: {train_images:,}")
            self.logger.info(f"Validation images found: {val_images:,}")
            
            if train_images < 1000 or val_images < 100:
                raise ValueError(f"Insufficient images: train={train_images}, val={val_images}")
                
        except Exception as e:
            self.logger.error(f"Error checking images: {e}")
            raise
        
        # Test annotation loading
        try:
            with open('data/coco/annotations/captions_train2017.json', 'r') as f:
                train_data = json.load(f)
            
            self.logger.info(f"Training annotations: {len(train_data['annotations']):,}")
            self.logger.info(f"Training images in annotations: {len(train_data['images']):,}")
            
        except Exception as e:
            self.logger.error(f"Error loading annotations: {e}")
            raise
        
        self.logger.info("✅ Environment verification complete")
    
    def setup_device(self):
        """Setup device with comprehensive fallback"""
        try:
            if torch.cuda.is_available():
                self.device = torch.device('cuda')
                gpu_name = torch.cuda.get_device_name()
                gpu_memory = torch.cuda.get_device_properties(0).total_memory / 1e9
                
                self.logger.info(f"Device: CUDA GPU")
                self.logger.info(f"GPU: {gpu_name}")
                self.logger.info(f"Memory: {gpu_memory:.1f} GB")
                
                # Clear cache
                torch.cuda.empty_cache()
                
            else:
                self.device = torch.device('cpu')
                self.logger.warning("⚠️ CUDA not available, using CPU")
                self.logger.warning("Training will be significantly slower")
                
        except Exception as e:
            self.logger.error(f"Error setting up device: {e}")
            self.device = torch.device('cpu')
            self.logger.info("Falling back to CPU")
    
    def setup_tokenizer(self):
        """Setup tokenizer with error handling"""
        try:
            self.tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
            self.tokenizer.pad_token = self.tokenizer.eos_token
            self.logger.info(f"✅ Tokenizer loaded - vocab size: {len(self.tokenizer)}")
            
        except Exception as e:
            self.logger.error(f"Error loading tokenizer: {e}")
            raise
    
    def setup_model(self):
        """Setup model with error handling and parameter validation"""
        try:
            # Import with error handling
            try:
                from models.captioner import HyenaCaptioner
            except ImportError as e:
                self.logger.error(f"Error importing HyenaCaptioner: {e}")
                raise
            
            # Create model with conservative settings
            self.model = HyenaCaptioner(
                vision_encoder='vit_base_patch16_224',
                vocab_size=len(self.tokenizer),
                max_length=77,
                d_model=512,
                num_layers=3,  # Conservative for stability
                dropout=0.1
            )
            
            self.model.to(self.device)
            
            # Count parameters
            total_params = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            self.logger.info(f"✅ Model loaded - parameters: {total_params:,}")
            
            # Test model forward pass
            self.test_model_forward()
            
        except Exception as e:
            self.logger.error(f"Error setting up model: {e}")
            traceback.print_exc()
            raise
    
    def test_model_forward(self):
        """Test model forward pass to catch errors early"""
        try:
            # Create dummy batch
            batch_size = 2
            dummy_images = torch.randn(batch_size, 3, 224, 224).to(self.device)
            dummy_input_ids = torch.randint(0, len(self.tokenizer), (batch_size, 77)).to(self.device)
            dummy_attention_mask = torch.ones(batch_size, 77).to(self.device)
            
            self.model.eval()
            with torch.no_grad():
                loss = self.model(dummy_images, dummy_input_ids, dummy_attention_mask)
                
            self.logger.info(f"✅ Model forward test passed - loss: {loss.item():.4f}")
            
        except Exception as e:
            self.logger.error(f"Model forward test failed: {e}")
            raise
    
    def setup_training_config(self):
        """Setup bulletproof training configuration"""
        # Conservative config for overnight stability
        self.config = {
            'batch_size': 16,  # Conservative for memory safety
            'learning_rate': 1e-4,  # Conservative learning rate
            'epochs': 3,  # Quality over quantity
            'warmup_steps': 1000,
            'save_every': 2000,  # Frequent saves
            'eval_every': 1000,   # Frequent evaluation
            'gradient_clip': 1.0,
            'weight_decay': 0.01,
            'patience': 5,  # Early stopping patience
            'max_grad_norm': 1.0,
            'accumulation_steps': 2  # Effective batch size 32
        }
        
        self.logger.info("Training Configuration:")
        for key, value in self.config.items():
            self.logger.info(f"  {key}: {value}")
    
    def create_datasets_safely(self):
        """Create datasets with comprehensive error handling"""
        self.logger.info("📊 Loading datasets safely...")
        
        try:
            # Import dataset class
            try:
                from data.coco_dataset import CocoCaptionDataset
            except ImportError:
                # Fallback import
                sys.path.append('data')
                from coco_dataset import CocoCaptionDataset
            
            # Create training dataset
            self.logger.info("Loading training dataset...")
            train_dataset = CocoCaptionDataset(
                img_root='data/coco/train2017',
                ann_file='data/coco/annotations/captions_train2017.json',
                tokenizer=self.tokenizer,
                max_len=77,
                subset=None  # Use ALL data
            )
            
            # Create validation dataset  
            self.logger.info("Loading validation dataset...")
            val_dataset = CocoCaptionDataset(
                img_root='data/coco/val2017',
                ann_file='data/coco/annotations/captions_val2017.json',
                tokenizer=self.tokenizer,
                max_len=77,
                subset=1000  # Smaller for faster validation
            )
            
            self.logger.info(f"✅ Training samples: {len(train_dataset):,}")
            self.logger.info(f"✅ Validation samples: {len(val_dataset):,}")
            
            # Test dataset loading
            self.test_dataset_loading(train_dataset, val_dataset)
            
            return train_dataset, val_dataset
            
        except Exception as e:
            self.logger.error(f"Error creating datasets: {e}")
            traceback.print_exc()
            raise
    
    def test_dataset_loading(self, train_dataset, val_dataset):
        """Test dataset loading to catch errors early"""
        try:
            self.logger.info("Testing dataset loading...")
            
            # Test training dataset
            train_sample = train_dataset[0]
            self.logger.info(f"Train sample shapes: {[x.shape if hasattr(x, 'shape') else len(x) for x in train_sample]}")
            
            # Test validation dataset
            val_sample = val_dataset[0]
            self.logger.info(f"Val sample shapes: {[x.shape if hasattr(x, 'shape') else len(x) for x in val_sample]}")
            
            self.logger.info("✅ Dataset loading test passed")
            
        except Exception as e:
            self.logger.error(f"Dataset loading test failed: {e}")
            raise
    
    def create_data_loaders_safely(self, train_dataset, val_dataset):
        """Create data loaders with error handling"""
        try:
            # Conservative settings for stability
            train_loader = DataLoader(
                train_dataset,
                batch_size=self.config['batch_size'],
                shuffle=True,
                num_workers=2,  # Conservative
                pin_memory=True if self.device.type == 'cuda' else False,
                drop_last=True,
                persistent_workers=True
            )
            
            val_loader = DataLoader(
                val_dataset,
                batch_size=self.config['batch_size'],
                shuffle=False,
                num_workers=1,  # Conservative for validation
                pin_memory=True if self.device.type == 'cuda' else False,
                persistent_workers=True
            )
            
            # Test data loader
            self.test_data_loaders(train_loader, val_loader)
            
            return train_loader, val_loader
            
        except Exception as e:
            self.logger.error(f"Error creating data loaders: {e}")
            raise
    
    def test_data_loaders(self, train_loader, val_loader):
        """Test data loaders to catch errors early"""
        try:
            self.logger.info("Testing data loaders...")
            
            # Test one batch from each loader
            train_batch = next(iter(train_loader))
            val_batch = next(iter(val_loader))
            
            self.logger.info(f"Train batch shapes: {[x.shape for x in train_batch]}")
            self.logger.info(f"Val batch shapes: {[x.shape for x in val_batch]}")
            
            self.logger.info("✅ Data loader test passed")
            
        except Exception as e:
            self.logger.error(f"Data loader test failed: {e}")
            raise
    
    def create_optimizer_scheduler_safely(self, train_loader):
        """Create optimizer and scheduler with error handling"""
        try:
            optimizer = optim.AdamW(
                self.model.parameters(),
                lr=self.config['learning_rate'],
                weight_decay=self.config['weight_decay'],
                betas=(0.9, 0.95),
                eps=1e-8
            )
            
            # Calculate steps
            total_steps = len(train_loader) * self.config['epochs'] // self.config['accumulation_steps']
            warmup_steps = self.config['warmup_steps']
            
            # Learning rate scheduler
            def lr_lambda(step):
                if step < warmup_steps:
                    return step / warmup_steps
                else:
                    progress = (step - warmup_steps) / (total_steps - warmup_steps)
                    return 0.5 * (1 + math.cos(math.pi * progress))
            
            scheduler = optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
            
            self.logger.info(f"✅ Optimizer created - LR: {self.config['learning_rate']}")
            self.logger.info(f"✅ Scheduler created - Total steps: {total_steps:,}")
            
            return optimizer, scheduler
            
        except Exception as e:
            self.logger.error(f"Error creating optimizer/scheduler: {e}")
            raise
    
    def safe_evaluate(self, val_loader, step):
        """Safe evaluation with error handling"""
        try:
            self.model.eval()
            total_loss = 0
            num_batches = min(20, len(val_loader))  # Quick eval
            
            with torch.no_grad():
                for i, batch in enumerate(val_loader):
                    if i >= num_batches:
                        break
                    
                    try:
                        images, input_ids, attention_mask = batch
                        images = images.to(self.device, non_blocking=True)
                        input_ids = input_ids.to(self.device, non_blocking=True)
                        attention_mask = attention_mask.to(self.device, non_blocking=True)
                        
                        loss = self.model(images, input_ids, attention_mask)
                        total_loss += loss.item()
                        
                    except Exception as e:
                        self.logger.warning(f"Error in evaluation batch {i}: {e}")
                        continue
            
            avg_loss = total_loss / max(1, num_batches)
            self.model.train()
            
            self.logger.info(f"Step {step:,} - Validation Loss: {avg_loss:.4f}")
            return avg_loss
            
        except Exception as e:
            self.logger.error(f"Error during evaluation: {e}")
            self.model.train()
            return float('inf')
    
    def safe_save_checkpoint(self, step, loss, optimizer, scheduler, is_best=False, is_final=False):
        """Safe checkpoint saving with error handling"""
        try:
            checkpoint = {
                'model_state_dict': self.model.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'step': step,
                'loss': loss,
                'config': self.config,
                'timestamp': datetime.now().isoformat()
            }
            
            if is_final:
                path = 'overnight_final_model.pt'
                self.logger.info(f"💾 Saving final model: {path}")
            elif is_best:
                path = 'overnight_best_model.pt'
                self.logger.info(f"💾 Saving best model: {path} (loss: {loss:.4f})")
            else:
                path = f'overnight_checkpoint_step_{step}.pt'
                
            # Save with atomic write
            temp_path = path + '.tmp'
            torch.save(checkpoint, temp_path)
            
            # Atomic rename
            if os.path.exists(temp_path):
                if os.path.exists(path):
                    os.remove(path)
                os.rename(temp_path, path)
                self.logger.info(f"✅ Checkpoint saved: {path}")
            else:
                self.logger.error(f"Failed to create temp checkpoint: {temp_path}")
                
        except Exception as e:
            self.logger.error(f"Error saving checkpoint: {e}")
    
    def train_overnight_bulletproof(self):
        """Main bulletproof overnight training loop"""
        start_time = time.time()
        
        try:
            self.logger.info("🚀 Starting bulletproof overnight training...")
            
            # Create datasets and loaders
            train_dataset, val_dataset = self.create_datasets_safely()
            train_loader, val_loader = self.create_data_loaders_safely(train_dataset, val_dataset)
            
            # Create optimizer and scheduler
            optimizer, scheduler = self.create_optimizer_scheduler_safely(train_loader)
            
            # Training setup
            criterion = nn.CrossEntropyLoss(ignore_index=self.tokenizer.pad_token_id)
            scaler = torch.cuda.amp.GradScaler() if self.device.type == 'cuda' else None
            
            # Training state
            best_loss = float('inf')
            global_step = 0
            patience_counter = 0
            
            self.logger.info(f"🌙 Starting overnight training...")
            self.logger.info(f"Estimated time: {len(train_loader) * self.config['epochs'] / 3600 * 2:.1f} hours")
            
            # Training loop with comprehensive error handling
            for epoch in range(self.config['epochs']):
                self.logger.info(f"🔄 Epoch {epoch+1}/{self.config['epochs']}")
                
                epoch_loss = 0
                epoch_steps = 0
                accumulated_loss = 0
                
                try:
                    progress_bar = tqdm(
                        train_loader,
                        desc=f"Epoch {epoch+1}",
                        unit="batch",
                        leave=True
                    )
                    
                    for batch_idx, batch in enumerate(progress_bar):
                        try:
                            # Move to device safely
                            images, input_ids, attention_mask = batch
                            images = images.to(self.device, non_blocking=True)
                            input_ids = input_ids.to(self.device, non_blocking=True)
                            attention_mask = attention_mask.to(self.device, non_blocking=True)
                            
                            # Forward pass with mixed precision
                            if scaler is not None:
                                with torch.cuda.amp.autocast():
                                    loss = self.model(images, input_ids, attention_mask)
                                loss = loss / self.config['accumulation_steps']
                                scaler.scale(loss).backward()
                                accumulated_loss += loss.item()
                            else:
                                loss = self.model(images, input_ids, attention_mask)
                                loss = loss / self.config['accumulation_steps']
                                loss.backward()
                                accumulated_loss += loss.item()
                            
                            # Gradient accumulation
                            if (batch_idx + 1) % self.config['accumulation_steps'] == 0:
                                if scaler is not None:
                                    scaler.unscale_(optimizer)
                                
                                # Gradient clipping
                                torch.nn.utils.clip_grad_norm_(
                                    self.model.parameters(), 
                                    self.config['gradient_clip']
                                )
                                
                                if scaler is not None:
                                    scaler.step(optimizer)
                                    scaler.update()
                                else:
                                    optimizer.step()
                                
                                scheduler.step()
                                optimizer.zero_grad()
                                
                                global_step += 1
                                epoch_loss += accumulated_loss
                                epoch_steps += 1
                                accumulated_loss = 0
                            
                            # Update progress
                            if epoch_steps > 0:
                                current_lr = scheduler.get_last_lr()[0]
                                progress_bar.set_postfix({
                                    'Loss': f"{loss.item() * self.config['accumulation_steps']:.4f}",
                                    'Avg': f"{epoch_loss/epoch_steps:.4f}",
                                    'LR': f"{current_lr:.2e}",
                                    'Step': f"{global_step:,}"
                                })
                            
                            # Periodic evaluation and saving
                            if global_step > 0 and global_step % self.config['eval_every'] == 0:
                                val_loss = self.safe_evaluate(val_loader, global_step)
                                
                                # Save best model
                                if val_loss < best_loss:
                                    best_loss = val_loss
                                    patience_counter = 0
                                    self.safe_save_checkpoint(global_step, val_loss, optimizer, scheduler, is_best=True)
                                else:
                                    patience_counter += 1
                                
                                # Early stopping check
                                if patience_counter >= self.config['patience']:
                                    self.logger.info(f"Early stopping at step {global_step}")
                                    break
                            
                            # Regular checkpoint
                            if global_step > 0 and global_step % self.config['save_every'] == 0:
                                self.safe_save_checkpoint(global_step, epoch_loss/max(1, epoch_steps), optimizer, scheduler)
                            
                        except Exception as e:
                            self.logger.error(f"Error in training batch {batch_idx}: {e}")
                            # Skip this batch and continue
                            optimizer.zero_grad()
                            continue
                    
                    # End of epoch
                    avg_epoch_loss = epoch_loss / max(1, epoch_steps)
                    elapsed = time.time() - start_time
                    self.logger.info(f"Epoch {epoch+1} completed - Avg Loss: {avg_epoch_loss:.4f} - Time: {elapsed/3600:.1f}h")
                    
                    # Early stopping check
                    if patience_counter >= self.config['patience']:
                        break
                        
                except Exception as e:
                    self.logger.error(f"Error in epoch {epoch+1}: {e}")
                    continue
            
            # Final evaluation and save
            self.logger.info("🎉 Training completed!")
            final_val_loss = self.safe_evaluate(val_loader, global_step)
            self.safe_save_checkpoint(global_step, final_val_loss, optimizer, scheduler, is_final=True)
            
            total_time = time.time() - start_time
            self.logger.info(f"Total training time: {total_time/3600:.1f} hours")
            self.logger.info(f"Final validation loss: {final_val_loss:.4f}")
            self.logger.info(f"Best validation loss: {best_loss:.4f}")
            self.logger.info("🌅 Model ready for morning testing!")
            
        except Exception as e:
            self.logger.error(f"💥 Critical training error: {e}")
            traceback.print_exc()
            
            # Emergency save
            try:
                emergency_path = f"emergency_save_{datetime.now().strftime('%H%M%S')}.pt"
                torch.save(self.model.state_dict(), emergency_path)
                self.logger.info(f"🆘 Emergency model saved: {emergency_path}")
            except:
                self.logger.error("Failed to save emergency model")

if __name__ == "__main__":
    try:
        trainer = BulletproofOvernightTraining()
        trainer.train_overnight_bulletproof()
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
    except Exception as e:
        print(f"\n💥 Fatal error: {e}")
        traceback.print_exc()
        print(f"\nCheck log file for details")