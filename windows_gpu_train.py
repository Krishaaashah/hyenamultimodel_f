#!/usr/bin/env python3
"""
Windows-compatible GPU training script that avoids multiprocessing issues
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import sys
import argparse
from tqdm import tqdm

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from data.coco_dataset import CocoCaptionDataset
from models.captioner import VisionEncoderViT, HyenaCaptioner

def main():
    parser = argparse.ArgumentParser(description='Windows-Compatible GPU Training for Hyena Image Captioning')
    parser.add_argument('--img_root', type=str, default='data/coco/train2017', help='Path to images')
    parser.add_argument('--train_ann', type=str, default='data/coco/annotations/captions_train2017.filtered.json', help='Path to annotations')
    parser.add_argument('--epochs', type=int, default=2, help='Number of epochs')
    parser.add_argument('--batch_size', type=int, default=16, help='Batch size')
    parser.add_argument('--lr', type=float, default=1e-4, help='Learning rate')
    parser.add_argument('--subset', type=int, default=500, help='Use subset of data')
    parser.add_argument('--d_model', type=int, default=512, help='Model dimension')
    
    args = parser.parse_args()
    
    # Check GPU
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🚀 Training on: {device}")
    
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Create dataset - CRITICAL: num_workers=0 to avoid Windows multiprocessing issues
    print(f"📊 Loading dataset from {args.train_ann}")
    dataset = CocoCaptionDataset(args.img_root, args.train_ann, subset_size=args.subset)
    dataloader = DataLoader(
        dataset, 
        batch_size=args.batch_size, 
        shuffle=True, 
        num_workers=0,  # MUST be 0 on Windows
        pin_memory=False,  # Disable pin_memory for stability
        persistent_workers=False
    )
    
    print(f"📊 Training dataset size: {len(dataset)} samples")
    print(f"🏃 Batch size: {args.batch_size}, Batches per epoch: {len(dataloader)}")
    
    # Create models
    print("🔧 Creating models...")
    vision_encoder = VisionEncoderViT(d_model=args.d_model, device=device)
    hyena_captioner = HyenaCaptioner(
        vocab_size=dataset.tokenizer.vocab_size,
        d_model=args.d_model,
        n_layers=3,
        device=device
    )
    
    # Move to GPU
    vision_encoder = vision_encoder.to(device)
    hyena_captioner = hyena_captioner.to(device)
    
    # Count parameters
    total_params = sum(p.numel() for p in vision_encoder.parameters() if p.requires_grad) + \
                   sum(p.numel() for p in hyena_captioner.parameters() if p.requires_grad)
    print(f"🔧 Trainable parameters: {total_params:,}")
    
    # Optimizer and scheduler
    optimizer = AdamW(
        list(vision_encoder.parameters()) + list(hyena_captioner.parameters()),
        lr=args.lr,
        weight_decay=0.01
    )
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs * len(dataloader))
    
    # Loss function
    criterion = nn.CrossEntropyLoss(ignore_index=dataset.tokenizer.pad_token_id)
    
    print(f"🔥 Starting training for {args.epochs} epochs...")
    
    # Training loop
    for epoch in range(args.epochs):
        vision_encoder.train()
        hyena_captioner.train()
        
        total_loss = 0.0
        num_batches = 0
        
        # Progress bar
        pbar = tqdm(dataloader, desc=f"Epoch {epoch+1}/{args.epochs}")
        
        for batch_idx, (images, input_ids, attention_mask) in enumerate(pbar):
            try:
                # Move to GPU
                images = images.to(device, non_blocking=True)
                input_ids = input_ids.to(device, non_blocking=True)
                attention_mask = attention_mask.to(device, non_blocking=True)
                
                # Clear gradients
                optimizer.zero_grad()
                
                # Forward pass
                # Encode images
                visual_features = vision_encoder(images)
                
                # Prepare target tokens (shifted by 1 for teacher forcing)
                target_ids = input_ids[:, 1:].contiguous()
                input_tokens = input_ids[:, :-1].contiguous()
                
                # Decode captions
                logits = hyena_captioner(input_tokens, visual_features)
                
                # Compute loss
                loss = criterion(logits.view(-1, logits.size(-1)), target_ids.view(-1))
                
                # Backward pass
                loss.backward()
                
                # Gradient clipping
                torch.nn.utils.clip_grad_norm_(
                    list(vision_encoder.parameters()) + list(hyena_captioner.parameters()), 
                    max_norm=1.0
                )
                
                # Update parameters
                optimizer.step()
                scheduler.step()
                
                # Update metrics
                total_loss += loss.item()
                num_batches += 1
                
                # Update progress bar
                avg_loss = total_loss / num_batches
                pbar.set_postfix({
                    'Loss': f'{loss.item():.4f}',
                    'Avg': f'{avg_loss:.4f}',
                    'LR': f'{scheduler.get_last_lr()[0]:.2e}'
                })
                
                # Log every 10 batches
                if (batch_idx + 1) % 10 == 0:
                    print(f"  Batch {batch_idx+1}/{len(dataloader)}: Loss = {loss.item():.4f}, Avg = {avg_loss:.4f}")
                
                # Clear cache periodically
                if device.type == 'cuda' and (batch_idx + 1) % 5 == 0:
                    torch.cuda.empty_cache()
                    
            except Exception as e:
                print(f"❌ Error in batch {batch_idx}: {e}")
                continue
        
        # End of epoch
        avg_epoch_loss = total_loss / max(num_batches, 1)
        print(f"✅ Epoch {epoch+1} completed! Average loss: {avg_epoch_loss:.4f}")
        
        # Save checkpoint
        checkpoint_path = f"hyena_checkpoint_epoch_{epoch+1}.pth"
        torch.save({
            'epoch': epoch + 1,
            'vision_encoder_state_dict': vision_encoder.state_dict(),
            'hyena_captioner_state_dict': hyena_captioner.state_dict(),
            'optimizer_state_dict': optimizer.state_dict(),
            'loss': avg_epoch_loss,
        }, checkpoint_path)
        print(f"💾 Checkpoint saved: {checkpoint_path}")
    
    print("🎉 Training completed successfully!")
    print(f"💾 Final model saved as hyena_checkpoint_epoch_{args.epochs}.pth")

if __name__ == "__main__":
    main()