#!/usr/bin/env python3
"""
FIXED GPU training script that actually works and produces meaningful captions
"""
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

print("🚀 Starting FIXED GPU training...")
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

# Create dataset with manageable subset
dataset = CocoCaptionDataset(
    'data/coco/train2017', 
    'data/coco/annotations/captions_train2017.filtered.json', 
    tokenizer=tokenizer,
            subset=2000  # Much more data for real learning
)

# CRITICAL: num_workers=0 for Windows compatibility
dataloader = DataLoader(
    dataset, 
    batch_size=16,  # Larger batch for better learning
    shuffle=True, 
    num_workers=0,  # Must be 0 on Windows
    pin_memory=False
)

print(f"📊 Dataset loaded: {len(dataset)} samples, {len(dataloader)} batches")

# Create models with proper parameters
print("🔧 Creating models...")
vision_encoder = VisionEncoderViT(pretrained=True, proj_dim=512)
hyena_captioner = HyenaCaptioner(
    vocab_size=tokenizer.vocab_size,
    d_model=512,
    n_layers=3,
    pad_token_id=tokenizer.pad_token_id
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
    lr=2e-4,  # Higher learning rate for faster learning
    weight_decay=0.01
)
criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

print("🔥 Starting training...")

# Training loop
epochs = 8  # More epochs for real learning
for epoch in range(epochs):
    vision_encoder.train()
    hyena_captioner.train()
    
    total_loss = 0.0
    num_batches = 0
    successful_batches = 0
    
    for batch_idx, (images, input_ids, attention_mask) in enumerate(dataloader):
        try:
            # Move to GPU
            images = images.to(device)
            input_ids = input_ids.to(device)
            
            # Clear gradients
            optimizer.zero_grad()
            
            # Debug: Print tensor shapes
            if batch_idx == 0 and epoch == 0:
                print(f"  📐 Debug shapes:")
                print(f"    Images: {images.shape}")
                print(f"    Input IDs: {input_ids.shape}")
            
            # Encode images
            visual_features = vision_encoder(images)  # Should be [B, 1, 512]
            
            if batch_idx == 0 and epoch == 0:
                print(f"    Visual features: {visual_features.shape}")
            
            # Prepare tokens for teacher forcing
            target_ids = input_ids[:, 1:].contiguous()  # Remove first token for targets
            input_tokens = input_ids[:, :-1].contiguous()  # Remove last token for inputs
            
            if batch_idx == 0 and epoch == 0:
                print(f"    Input tokens: {input_tokens.shape}")
                print(f"    Target IDs: {target_ids.shape}")
            
            # Generate captions with FIXED order: (img_feats, input_ids)
            logits = hyena_captioner(visual_features, input_tokens)
            
            if batch_idx == 0 and epoch == 0:
                print(f"    Logits: {logits.shape}")
            
            # FIXED: Use reshape instead of view
            logits_flat = logits.reshape(-1, logits.size(-1))
            targets_flat = target_ids.reshape(-1)
            
            if batch_idx == 0 and epoch == 0:
                print(f"    Logits flat: {logits_flat.shape}")
                print(f"    Targets flat: {targets_flat.shape}")
            
            # Compute loss
            loss = criterion(logits_flat, targets_flat)
            
            # Check if loss is valid
            if torch.isnan(loss) or torch.isinf(loss):
                print(f"  ⚠️  Skipping batch {batch_idx}: Invalid loss {loss.item()}")
                continue
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(
                list(vision_encoder.parameters()) + list(hyena_captioner.parameters()), 
                max_norm=1.0
            )
            
            # Update parameters
            optimizer.step()
            
            # Update metrics
            total_loss += loss.item()
            num_batches += 1
            successful_batches += 1
            
            # Log progress every few batches
            if (batch_idx + 1) % 5 == 0:
                avg_loss = total_loss / successful_batches
                print(f"  Batch {batch_idx+1}/{len(dataloader)}: Loss = {loss.item():.4f}, Avg = {avg_loss:.4f}")
            
            # Clear cache periodically
            if device.type == 'cuda' and (batch_idx + 1) % 3 == 0:
                torch.cuda.empty_cache()
                
        except Exception as e:
            print(f"❌ Error in batch {batch_idx}: {e}")
            import traceback
            traceback.print_exc()
            continue
    
    # End of epoch
    if successful_batches > 0:
        avg_epoch_loss = total_loss / successful_batches
        print(f"✅ Epoch {epoch+1} completed! Successful batches: {successful_batches}/{len(dataloader)}, Average loss: {avg_epoch_loss:.4f}")
    else:
        print(f"❌ Epoch {epoch+1} failed! No successful batches.")
        break

# Save model if training was successful
if successful_batches > 0:
    print("💾 Saving model...")
    checkpoint_path = "fixed_trained_model.pth"
    torch.save({
        'vision_encoder_state_dict': vision_encoder.state_dict(),
        'hyena_captioner_state_dict': hyena_captioner.state_dict(),
        'tokenizer_vocab_size': tokenizer.vocab_size,
        'loss': avg_epoch_loss,
    }, checkpoint_path)
    print(f"✅ Model saved as {checkpoint_path}")

    # Test generation with the generate method
    print("🧪 Testing caption generation...")
    vision_encoder.eval()
    hyena_captioner.eval()

    # Get a sample image
    sample_images, sample_input_ids, _ = next(iter(dataloader))
    test_image = sample_images[0:1].to(device)

    with torch.no_grad():
        visual_features = vision_encoder(test_image)
        
        # Use the model's built-in generate method
        try:
            generated_caption = hyena_captioner.generate(
                visual_features, 
                tokenizer, 
                max_len=15, 
                device=device
            )
            print(f"🎯 Generated caption: '{generated_caption[0]}'")
        except Exception as e:
            print(f"❌ Generation failed: {e}")
            # Fallback simple generation
            generated_tokens = []
            input_token = torch.tensor([[tokenizer.cls_token_id]], device=device)
            
            for _ in range(10):
                logits = hyena_captioner(visual_features, input_token)
                next_token = torch.argmax(logits[:, -1, :], dim=-1, keepdim=True)
                token_id = next_token.item()
                
                if token_id == tokenizer.sep_token_id or token_id == tokenizer.pad_token_id:
                    break
                
                generated_tokens.append(token_id)
                input_token = torch.cat([input_token, next_token], dim=1)
            
            generated_caption = tokenizer.decode(generated_tokens, skip_special_tokens=True)
            print(f"🎯 Generated caption (fallback): '{generated_caption}'")

    print("📝 Training complete! Model should now generate meaningful captions.")
else:
    print("❌ Training failed completely. Check the error messages above.")