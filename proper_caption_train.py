#!/usr/bin/env python3
"""
Enhanced training script that produces PROPER meaningful captions
"""
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
import json
from PIL import Image
from torchvision import transforms
from transformers import BertTokenizer

print("🚀 Training for PROPER caption generation...")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Import our models
sys.path.append('.')
from models.captioner import VisionEncoderViT, HyenaCaptioner
from data.coco_dataset import CocoCaptionDataset
from transformers import BertTokenizer

print("📊 Loading dataset...")
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Use more data for better learning
dataset = CocoCaptionDataset(
    'data/coco/train2017', 
    'data/coco/annotations/captions_train2017.filtered.json', 
    tokenizer=tokenizer,
    subset=300  # More samples for better captions
)

dataloader = DataLoader(
    dataset, 
    batch_size=8,  # Slightly larger batch
    shuffle=True, 
    num_workers=0,
    pin_memory=False
)

print(f"📊 Dataset loaded: {len(dataset)} samples, {len(dataloader)} batches")

# Create models
print("🔧 Creating models...")
vision_encoder = VisionEncoderViT(pretrained=True, proj_dim=512)
hyena_captioner = HyenaCaptioner(
    vocab_size=tokenizer.vocab_size,
    d_model=512,
    n_layers=3,
    pad_token_id=tokenizer.pad_token_id
)

vision_encoder = vision_encoder.to(device)
hyena_captioner = hyena_captioner.to(device)

total_params = sum(p.numel() for p in vision_encoder.parameters() if p.requires_grad) + \
               sum(p.numel() for p in hyena_captioner.parameters() if p.requires_grad)
print(f"🔧 Trainable parameters: {total_params:,}")

# Better optimizer settings for caption quality
optimizer = AdamW(
    list(vision_encoder.parameters()) + list(hyena_captioner.parameters()),
    lr=3e-5,  # Lower learning rate for stability
    weight_decay=0.01,
    betas=(0.9, 0.999)
)

# Add learning rate scheduler
scheduler = CosineAnnealingLR(optimizer, T_max=300)  # Smooth learning rate decay

criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

print("🔥 Starting enhanced training...")

# Train for more epochs
epochs = 3  # More epochs for better learning
best_loss = float('inf')

for epoch in range(epochs):
    vision_encoder.train()
    hyena_captioner.train()
    
    total_loss = 0.0
    successful_batches = 0
    
    for batch_idx, (images, input_ids, attention_mask) in enumerate(dataloader):
        try:
            images = images.to(device)
            input_ids = input_ids.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            visual_features = vision_encoder(images)
            
            # Teacher forcing
            target_ids = input_ids[:, 1:].contiguous()
            input_tokens = input_ids[:, :-1].contiguous()
            
            logits = hyena_captioner(visual_features, input_tokens)
            
            # Loss computation
            logits_flat = logits.reshape(-1, logits.size(-1))
            targets_flat = target_ids.reshape(-1)
            
            loss = criterion(logits_flat, targets_flat)
            
            if torch.isnan(loss) or torch.isinf(loss):
                continue
            
            # Backward pass with gradient clipping
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(vision_encoder.parameters()) + list(hyena_captioner.parameters()), 
                max_norm=1.0
            )
            
            optimizer.step()
            scheduler.step()
            
            total_loss += loss.item()
            successful_batches += 1
            
            # Progress logging
            if (batch_idx + 1) % 10 == 0:
                avg_loss = total_loss / successful_batches
                lr = scheduler.get_last_lr()[0]
                print(f"  Epoch {epoch+1}, Batch {batch_idx+1}/{len(dataloader)}: Loss = {loss.item():.4f}, Avg = {avg_loss:.4f}, LR = {lr:.2e}")
            
            # Test generation during training
            if (batch_idx + 1) % 20 == 0:
                print("    🧪 Testing generation during training...")
                vision_encoder.eval()
                hyena_captioner.eval()
                
                with torch.no_grad():
                    test_img = images[0:1]
                    test_visual = vision_encoder(test_img)
                    
                    # Better generation with temperature
                    generated_tokens = []
                    current_input = torch.tensor([[tokenizer.cls_token_id]], device=device)
                    
                    for _ in range(12):
                        logits = hyena_captioner(test_visual, current_input)
                        
                        # Apply temperature for better sampling
                        next_token_logits = logits[0, -1, :] / 0.8  # Temperature = 0.8
                        
                        # Top-k sampling for better diversity
                        top_k = 50
                        top_k_logits, top_k_indices = torch.topk(next_token_logits, top_k)
                        probs = torch.softmax(top_k_logits, dim=-1)
                        
                        # Sample from top-k
                        sampled_idx = torch.multinomial(probs, 1)
                        next_token_id = top_k_indices[sampled_idx].item()
                        
                        if next_token_id in [tokenizer.sep_token_id, tokenizer.pad_token_id]:
                            break
                        
                        generated_tokens.append(next_token_id)
                        next_token_tensor = torch.tensor([[next_token_id]], device=device)
                        current_input = torch.cat([current_input, next_token_tensor], dim=1)
                    
                    test_caption = tokenizer.decode(generated_tokens, skip_special_tokens=True)
                    print(f"    Generated: '{test_caption}'")
                
                vision_encoder.train()
                hyena_captioner.train()
            
            if device.type == 'cuda' and (batch_idx + 1) % 5 == 0:
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"❌ Error in batch {batch_idx}: {e}")
            continue
    
    if successful_batches > 0:
        avg_epoch_loss = total_loss / successful_batches
        print(f"✅ Epoch {epoch+1} completed! Average loss: {avg_epoch_loss:.4f}")
        
        # Save best model
        if avg_epoch_loss < best_loss:
            best_loss = avg_epoch_loss
            checkpoint_path = f"best_caption_model_epoch_{epoch+1}.pth"
            torch.save({
                'epoch': epoch + 1,
                'vision_encoder_state_dict': vision_encoder.state_dict(),
                'hyena_captioner_state_dict': hyena_captioner.state_dict(),
                'optimizer_state_dict': optimizer.state_dict(),
                'scheduler_state_dict': scheduler.state_dict(),
                'loss': avg_epoch_loss,
                'tokenizer_vocab_size': tokenizer.vocab_size,
            }, checkpoint_path)
            print(f"💾 Best model saved: {checkpoint_path}")

print("🎉 Enhanced training completed!")

# Final comprehensive test
print("🧪 Final caption generation test...")
vision_encoder.eval()
hyena_captioner.eval()

# Test on multiple images
test_samples = min(3, len(dataset))
for i in range(test_samples):
    test_image, actual_tokens, _ = dataset[i]
    test_image = test_image.unsqueeze(0).to(device)
    
    with torch.no_grad():
        visual_features = vision_encoder(test_image)
        
        # Enhanced generation with beam search-like approach
        generated_tokens = []
        current_input = torch.tensor([[tokenizer.cls_token_id]], device=device)
        
        for step in range(15):
            logits = hyena_captioner(visual_features, current_input)
            next_token_logits = logits[0, -1, :]
            
            # Temperature sampling for better quality
            temperature = 0.7
            scaled_logits = next_token_logits / temperature
            
            # Top-p (nucleus) sampling
            sorted_logits, sorted_indices = torch.sort(scaled_logits, descending=True)
            cumulative_probs = torch.cumsum(torch.softmax(sorted_logits, dim=-1), dim=-1)
            
            # Remove tokens with cumulative probability above the threshold
            sorted_indices_to_remove = cumulative_probs > 0.9
            sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
            sorted_indices_to_remove[0] = 0
            
            indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)
            scaled_logits[indices_to_remove] = float('-inf')
            
            # Sample
            probs = torch.softmax(scaled_logits, dim=-1)
            next_token_id = torch.multinomial(probs, 1).item()
            
            if next_token_id in [tokenizer.sep_token_id, tokenizer.pad_token_id]:
                break
            
            generated_tokens.append(next_token_id)
            next_token_tensor = torch.tensor([[next_token_id]], device=device)
            current_input = torch.cat([current_input, next_token_tensor], dim=1)
        
        generated_caption = tokenizer.decode(generated_tokens, skip_special_tokens=True)
        actual_caption = tokenizer.decode(actual_tokens, skip_special_tokens=True)
        
        print(f"\n📸 Test Image {i+1}:")
        print(f"🎯 Generated: '{generated_caption}'")
        print(f"📝 Actual:    '{actual_caption}'")

print(f"\n🎉 COMPLETE! Best model saved with loss: {best_loss:.4f}")
print("🚀 Your model should now generate meaningful captions!")