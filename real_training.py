#!/usr/bin/env python3
"""
REAL TRAINING: Actually teach the model to see and describe what's in images
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
import sys
from transformers import BertTokenizer
import random

print("🎯 REAL TRAINING FOR ACTUAL IMAGE UNDERSTANDING")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

sys.path.append('.')
from models.captioner import VisionEncoderViT, HyenaCaptioner  
from data.coco_dataset import CocoCaptionDataset

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Use MUCH more data for real learning
dataset = CocoCaptionDataset(
    'data/coco/train2017', 
    'data/coco/annotations/captions_train2017.filtered.json', 
    tokenizer=tokenizer,
    subset=1000  # Much more data
)

dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)
print(f"📊 Training on {len(dataset)} samples")

# Create models
vision_encoder = VisionEncoderViT(pretrained=True, proj_dim=512).to(device)
hyena_captioner = HyenaCaptioner(
    vocab_size=tokenizer.vocab_size,
    d_model=512,
    n_layers=3,
    pad_token_id=tokenizer.pad_token_id
).to(device)

# MUCH more aggressive training for real learning
optimizer = AdamW(
    list(vision_encoder.parameters()) + list(hyena_captioner.parameters()),
    lr=5e-4,  # Higher learning rate
    weight_decay=0.01
)

criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

print("🔥 INTENSIVE TRAINING FOR REAL UNDERSTANDING...")

# Train for many epochs until it learns
best_loss = float('inf')
for epoch in range(10):  # Many epochs
    vision_encoder.train()
    hyena_captioner.train()
    
    total_loss = 0
    batch_count = 0
    
    print(f"\nEpoch {epoch+1}/10:")
    
    for batch_idx, (images, input_ids, attention_mask) in enumerate(dataloader):
        try:
            images = images.to(device)
            input_ids = input_ids.to(device)
            
            optimizer.zero_grad()
            
            # Forward pass
            visual_features = vision_encoder(images)
            target_ids = input_ids[:, 1:].contiguous()
            input_tokens = input_ids[:, :-1].contiguous()
            
            logits = hyena_captioner(visual_features, input_tokens)
            loss = criterion(logits.reshape(-1, logits.size(-1)), target_ids.reshape(-1))
            
            if not torch.isnan(loss):
                loss.backward()
                torch.nn.utils.clip_grad_norm_(
                    list(vision_encoder.parameters()) + list(hyena_captioner.parameters()), 
                    max_norm=1.0
                )
                optimizer.step()
                
                total_loss += loss.item()
                batch_count += 1
                
                if (batch_idx + 1) % 25 == 0:
                    avg_loss = total_loss / batch_count
                    print(f"  Batch {batch_idx+1}: Loss = {avg_loss:.4f}")
                    
                    # Test during training
                    if (batch_idx + 1) % 50 == 0:
                        vision_encoder.eval()
                        hyena_captioner.eval()
                        
                        with torch.no_grad():
                            test_visual = visual_features[0:1]
                            generated_ids = []
                            current = torch.tensor([[tokenizer.cls_token_id]], device=device)
                            
                            for _ in range(8):
                                logits = hyena_captioner(test_visual, current)
                                next_token = torch.argmax(logits[0, -1, :]).item()
                                
                                if next_token in [tokenizer.sep_token_id, tokenizer.pad_token_id]:
                                    break
                                    
                                generated_ids.append(next_token)
                                current = torch.cat([current, torch.tensor([[next_token]], device=device)], dim=1)
                            
                            test_caption = tokenizer.decode(generated_ids, skip_special_tokens=True)
                            actual_caption = tokenizer.decode(input_ids[0], skip_special_tokens=True)
                            print(f"    Generated: '{test_caption}'")
                            print(f"    Actual:    '{actual_caption}'")
                        
                        vision_encoder.train()
                        hyena_captioner.train()
            
        except Exception as e:
            print(f"❌ Batch {batch_idx} error: {e}")
            continue
    
    avg_loss = total_loss / max(batch_count, 1)
    print(f"  Epoch {epoch+1} complete: Loss = {avg_loss:.4f}")
    
    if avg_loss < best_loss:
        best_loss = avg_loss
        torch.save({
            'vision_encoder_state_dict': vision_encoder.state_dict(),
            'hyena_captioner_state_dict': hyena_captioner.state_dict(),
            'loss': avg_loss,
        }, 'real_trained_model.pth')
        print(f"  💾 Best model saved: {avg_loss:.4f}")

print(f"\n✅ REAL TRAINING COMPLETE! Final loss: {best_loss:.4f}")

# Test the really trained model
print("\n🧪 TESTING REAL UNDERSTANDING...")
vision_encoder.eval()
hyena_captioner.eval()

def test_real_generation(visual_features):
    """Test real caption generation"""
    generated_ids = []
    current = torch.tensor([[tokenizer.cls_token_id]], device=device)
    
    for _ in range(12):
        with torch.no_grad():
            logits = hyena_captioner(visual_features, current)
            next_token = torch.argmax(logits[0, -1, :]).item()
            
            if next_token in [tokenizer.sep_token_id, tokenizer.pad_token_id]:
                break
                
            generated_ids.append(next_token)
            current = torch.cat([current, torch.tensor([[next_token]], device=device)], dim=1)
    
    return tokenizer.decode(generated_ids, skip_special_tokens=True)

# Final test
test_dataset = CocoCaptionDataset(
    'data/coco/train2017', 
    'data/coco/annotations/captions_train2017.filtered.json', 
    tokenizer=tokenizer,
    subset=5
)

for i in range(len(test_dataset)):
    test_image, actual_tokens, _ = test_dataset[i]
    test_image = test_image.unsqueeze(0).to(device)
    
    with torch.no_grad():
        visual_features = vision_encoder(test_image)
        generated = test_real_generation(visual_features)
        actual = tokenizer.decode(actual_tokens, skip_special_tokens=True)
        
        print(f"\n📸 Image {i+1}:")
        print(f"🎯 Generated: '{generated}'")
        print(f"📝 Actual:    '{actual}'")

print(f"\n🎉 REAL TRAINING COMPLETE!")
print(f"📊 Best loss achieved: {best_loss:.4f}")
print("🚀 Model should now understand images much better!")