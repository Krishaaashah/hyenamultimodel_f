#!/usr/bin/env python3
import os
import sys
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
import json
from PIL import Image
from torchvision import transforms
from transformers import BertTokenizer

print("🚀 Starting direct GPU training...")
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
if device.type == 'cuda':
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Import our models directly
sys.path.append('.')
from models.captioner import VisionEncoderViT, HyenaCaptioner
from data.coco_dataset import CocoCaptionDataset
from transformers import BertTokenizer

print("📊 Loading dataset...")
# Create tokenizer first
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Create dataset with smaller subset for quick training
dataset = CocoCaptionDataset(
    'data/coco/train2017', 
    'data/coco/annotations/captions_train2017.filtered.json', 
    tokenizer=tokenizer,
    subset=200  # Start with 200 samples for faster testing
)

# CRITICAL: num_workers=0 for Windows compatibility
dataloader = DataLoader(
    dataset, 
    batch_size=8,  # Smaller batch for stability
    shuffle=True, 
    num_workers=0,  # Must be 0 on Windows
    pin_memory=False
)

print(f"📊 Dataset loaded: {len(dataset)} samples, {len(dataloader)} batches")

# Create models
print("🔧 Creating models...")
vision_encoder = VisionEncoderViT(pretrained=True, proj_dim=512)
hyena_captioner = HyenaCaptioner(
    vocab_size=tokenizer.vocab_size,
    d_model=512,
    n_layers=3
)

# Move to GPU
vision_encoder = vision_encoder.to(device)
hyena_captioner = hyena_captioner.to(device)

# Count parameters
total_params = sum(p.numel() for p in vision_encoder.parameters() if p.requires_grad) + \
               sum(p.numel() for p in hyena_captioner.parameters() if p.requires_grad)
print(f"🔧 Trainable parameters: {total_params:,}")

# Optimizer and loss
optimizer = AdamW(
    list(vision_encoder.parameters()) + list(hyena_captioner.parameters()),
    lr=1e-4,
    weight_decay=0.01
)
criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

print("🔥 Starting training...")

# Training loop
epochs = 1  # Just 1 epoch for quick test
for epoch in range(epochs):
    vision_encoder.train()
    hyena_captioner.train()
    
    total_loss = 0.0
    num_batches = 0
    
    for batch_idx, (images, input_ids, attention_mask) in enumerate(dataloader):
        try:
            # Move to GPU
            images = images.to(device)
            input_ids = input_ids.to(device)
            
            # Forward pass
            optimizer.zero_grad()
            
            # Encode images
            visual_features = vision_encoder(images)
            
            # Prepare tokens for teacher forcing
            target_ids = input_ids[:, 1:].contiguous()
            input_tokens = input_ids[:, :-1].contiguous()
            
            # Generate captions
            logits = hyena_captioner(visual_features, input_tokens)
            
            # Compute loss
            loss = criterion(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1))
            
            # Backward pass
            loss.backward()
            torch.nn.utils.clip_grad_norm_(
                list(vision_encoder.parameters()) + list(hyena_captioner.parameters()), 
                max_norm=1.0
            )
            optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            
            # Log progress
            if (batch_idx + 1) % 5 == 0:
                avg_loss = total_loss / num_batches
                print(f"  Batch {batch_idx+1}/{len(dataloader)}: Loss = {loss.item():.4f}, Avg = {avg_loss:.4f}")
            
            # Clear cache
            if device.type == 'cuda' and (batch_idx + 1) % 3 == 0:
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"❌ Error in batch {batch_idx}: {e}")
            continue
    
    # End of epoch
    avg_epoch_loss = total_loss / max(num_batches, 1)
    print(f"✅ Epoch {epoch+1} completed! Average loss: {avg_epoch_loss:.4f}")

# Save model
print("💾 Saving model...")
checkpoint_path = "quick_trained_model.pth"
torch.save({
    'vision_encoder_state_dict': vision_encoder.state_dict(),
    'hyena_captioner_state_dict': hyena_captioner.state_dict(),
    'loss': avg_epoch_loss,
}, checkpoint_path)

print(f"✅ Model saved as {checkpoint_path}")
print("🎉 Quick training completed successfully!")

# Test generation
print("🧪 Testing caption generation...")
vision_encoder.eval()
hyena_captioner.eval()

# Get a sample image
sample_images, sample_input_ids, _ = next(iter(dataloader))
test_image = sample_images[0:1].to(device)

with torch.no_grad():
    visual_features = vision_encoder(test_image)
    
    # Generate caption
    generated_tokens = []
    input_token = torch.tensor([[tokenizer.cls_token_id]], device=device)
    
    for _ in range(20):  # Generate up to 20 tokens
        logits = hyena_captioner(visual_features, input_token)
        next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
        generated_tokens.append(next_token.item())
        
        if next_token.item() == tokenizer.sep_token_id:
            break
        
        input_token = torch.cat([input_token, next_token], dim=1)
    
    # Decode caption
    generated_caption = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    print(f"🎯 Generated caption: '{generated_caption}'")

print("📝 Training complete! Model is ready for evaluation.")