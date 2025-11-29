#!/usr/bin/env python3
"""
SIMPLE and EFFECTIVE training for proper captions - no complexity, just results
"""
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.optim import AdamW
import sys
from transformers import BertTokenizer

print("🎯 SIMPLE EFFECTIVE TRAINING FOR REAL CAPTIONS")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Device: {device}")

sys.path.append('.')
from models.captioner import VisionEncoderViT, HyenaCaptioner  
from data.coco_dataset import CocoCaptionDataset

tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# MORE data, LONGER training - that's what we need
dataset = CocoCaptionDataset(
    'data/coco/train2017', 
    'data/coco/annotations/captions_train2017.filtered.json', 
    tokenizer=tokenizer,
    subset=500  # Much more data
)

dataloader = DataLoader(dataset, batch_size=8, shuffle=True, num_workers=0)
print(f"Dataset: {len(dataset)} samples")

# Create models
vision_encoder = VisionEncoderViT(pretrained=True, proj_dim=512).to(device)
hyena_captioner = HyenaCaptioner(
    vocab_size=tokenizer.vocab_size,
    d_model=512,
    n_layers=3,
    pad_token_id=tokenizer.pad_token_id
).to(device)

# SIMPLE but effective training
optimizer = AdamW(
    list(vision_encoder.parameters()) + list(hyena_captioner.parameters()),
    lr=1e-4,
    weight_decay=0.01
)

criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

print("🔥 SERIOUS TRAINING - 5 EPOCHS FOR REAL LEARNING...")

# Train for MORE epochs
for epoch in range(5):
    vision_encoder.train()
    hyena_captioner.train()
    
    total_loss = 0
    batch_count = 0
    
    print(f"\nEpoch {epoch+1}/5:")
    
    for batch_idx, (images, input_ids, attention_mask) in enumerate(dataloader):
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
            
            if (batch_idx + 1) % 20 == 0:
                avg_loss = total_loss / batch_count
                print(f"  Batch {batch_idx+1}: Loss = {avg_loss:.4f}")
    
    avg_loss = total_loss / max(batch_count, 1)
    print(f"  Epoch {epoch+1} complete: Loss = {avg_loss:.4f}")

# Save the seriously trained model
torch.save({
    'vision_encoder_state_dict': vision_encoder.state_dict(),
    'hyena_captioner_state_dict': hyena_captioner.state_dict(),
    'loss': avg_loss,
}, 'seriously_trained_model.pth')

print("💾 Model saved as seriously_trained_model.pth")

# SIMPLE caption generation
def simple_generate(visual_features, max_len=12):
    """Dead simple generation - just greedy decode"""
    tokens = []
    current = torch.tensor([[tokenizer.cls_token_id]], device=device)
    
    for _ in range(max_len):
        with torch.no_grad():
            logits = hyena_captioner(visual_features, current)
            next_token = torch.argmax(logits[0, -1, :]).item()
            
            if next_token in [tokenizer.sep_token_id, tokenizer.pad_token_id]:
                break
                
            tokens.append(next_token)
            current = torch.cat([current, torch.tensor([[next_token]], device=device)], dim=1)
    
    return tokenizer.decode(tokens, skip_special_tokens=True)

print("\n🧪 TESTING SERIOUSLY TRAINED MODEL...")
vision_encoder.eval()
hyena_captioner.eval()

# Test on different images
for i in range(min(5, len(dataset))):
    test_image, actual_tokens, _ = dataset[i]
    test_image = test_image.unsqueeze(0).to(device)
    
    with torch.no_grad():
        visual_features = vision_encoder(test_image)
        generated = simple_generate(visual_features)
        actual = tokenizer.decode(actual_tokens, skip_special_tokens=True)
        
        print(f"\n📸 Image {i+1}:")
        print(f"🎯 Generated: '{generated}'")
        print(f"📝 Actual:    '{actual}'")

print(f"\n✅ TRAINING COMPLETE WITH {avg_loss:.4f} FINAL LOSS")
print("🎯 Model trained on 500 samples for 5 epochs")
print("🚀 Should produce much better captions now!")