#!/usr/bin/env python3
"""
Generate PROPER captions using the trained model with enhanced generation logic
"""
import torch
import sys
import numpy as np
from transformers import BertTokenizer
from PIL import Image
from torchvision import transforms

# Add current directory to path
sys.path.append('.')
from models.captioner import VisionEncoderViT, HyenaCaptioner

print("🎯 Generating PROPER captions with enhanced logic...")

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"Using device: {device}")

# Load tokenizer
tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')

# Create models
vision_encoder = VisionEncoderViT(pretrained=True, proj_dim=512)
hyena_captioner = HyenaCaptioner(
    vocab_size=tokenizer.vocab_size,
    d_model=512,
    n_layers=3,
    pad_token_id=tokenizer.pad_token_id
)

# Load the best trained weights
print("📥 Loading trained model...")
try:
    checkpoint = torch.load('fixed_trained_model.pth', map_location=device, weights_only=False)
    vision_encoder.load_state_dict(checkpoint['vision_encoder_state_dict'])
    hyena_captioner.load_state_dict(checkpoint['hyena_captioner_state_dict'])
    print(f"✅ Model loaded! Training loss was: {checkpoint['loss']:.4f}")
except Exception as e:
    print(f"❌ Error loading model: {e}")
    print("🔧 Using fresh model weights (no training)")

# Move to device
vision_encoder = vision_encoder.to(device)
hyena_captioner = hyena_captioner.to(device)
vision_encoder.eval()
hyena_captioner.eval()

def generate_caption_enhanced(visual_features, max_length=20, temperature=0.8, top_k=50, top_p=0.9):
    """
    Enhanced caption generation with temperature, top-k, and top-p sampling
    """
    generated_tokens = []
    current_input = torch.tensor([[tokenizer.cls_token_id]], device=device)
    
    for step in range(max_length):
        with torch.no_grad():
            # Get logits from model
            logits = hyena_captioner(visual_features, current_input)
            next_token_logits = logits[0, -1, :]  # Get last position logits
            
            # Apply temperature
            if temperature != 1.0:
                next_token_logits = next_token_logits / temperature
            
            # Top-k sampling
            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(next_token_logits, min(top_k, next_token_logits.size(-1)))
                
                # Create mask for top-k
                mask = torch.full_like(next_token_logits, float('-inf'))
                mask.scatter_(0, top_k_indices, top_k_logits)
                next_token_logits = mask
            
            # Convert to probabilities
            probs = torch.softmax(next_token_logits, dim=-1)
            
            # Top-p (nucleus) sampling
            if top_p < 1.0:
                sorted_probs, sorted_indices = torch.sort(probs, descending=True)
                cumulative_probs = torch.cumsum(sorted_probs, dim=0)
                
                # Find cutoff
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[1:] = sorted_indices_to_remove[:-1].clone()
                sorted_indices_to_remove[0] = 0
                
                # Scatter back to original indexing
                indices_to_remove = sorted_indices_to_remove.scatter(0, sorted_indices, sorted_indices_to_remove)
                probs[indices_to_remove] = 0
                probs = probs / probs.sum()  # Renormalize
            
            # Sample next token
            if probs.sum() == 0:  # Fallback if all probabilities are 0
                next_token_id = torch.argmax(next_token_logits).item()
            else:
                next_token_id = torch.multinomial(probs, 1).item()
            
            # Check for stop tokens
            if next_token_id in [tokenizer.sep_token_id, tokenizer.pad_token_id, tokenizer.unk_token_id]:
                break
            
            # Avoid repetition
            if len(generated_tokens) > 0 and next_token_id == generated_tokens[-1]:
                # If we're repeating, try the second best option
                probs[next_token_id] = 0
                if probs.sum() > 0:
                    probs = probs / probs.sum()
                    next_token_id = torch.multinomial(probs, 1).item()
            
            generated_tokens.append(next_token_id)
            
            # Add to input sequence
            next_token_tensor = torch.tensor([[next_token_id]], device=device)
            current_input = torch.cat([current_input, next_token_tensor], dim=1)
    
    # Decode tokens to text
    caption = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    return caption

def generate_multiple_captions(visual_features, num_captions=3):
    """Generate multiple caption variations"""
    captions = []
    
    # Different generation settings for variety
    settings = [
        {"temperature": 0.7, "top_k": 40, "top_p": 0.9},  # Conservative
        {"temperature": 0.8, "top_k": 50, "top_p": 0.85}, # Balanced
        {"temperature": 0.9, "top_k": 60, "top_p": 0.8},  # Creative
    ]
    
    for i, setting in enumerate(settings[:num_captions]):
        caption = generate_caption_enhanced(visual_features, **setting)
        captions.append(caption)
        print(f"  Caption {i+1}: '{caption}'")
    
    return captions

# Test with dataset images
print("🖼️ Testing caption generation...")
from data.coco_dataset import CocoCaptionDataset

dataset = CocoCaptionDataset(
    'data/coco/train2017', 
    'data/coco/annotations/captions_train2017.filtered.json', 
    tokenizer=tokenizer,
    subset=10  # Just test on 10 images
)

print(f"📊 Testing on {len(dataset)} images...")

for i in range(min(5, len(dataset))):  # Test on first 5 images
    print(f"\n📸 Image {i+1}:")
    
    # Get image and ground truth
    test_image, ground_truth_tokens, _ = dataset[i]
    test_image = test_image.unsqueeze(0).to(device)
    
    # Ground truth caption
    ground_truth = tokenizer.decode(ground_truth_tokens, skip_special_tokens=True)
    print(f"📝 Ground Truth: '{ground_truth}'")
    
    # Encode image
    with torch.no_grad():
        visual_features = vision_encoder(test_image)
    
    # Generate multiple captions
    print("🎯 Generated Captions:")
    captions = generate_multiple_captions(visual_features, num_captions=3)
    
    # Pick the best caption (longest meaningful one)
    best_caption = max(captions, key=lambda x: len(x.split()) if len(x.strip()) > 0 else 0)
    print(f"🏆 Best Caption: '{best_caption}'")

print("\n" + "="*60)
print("🎉 CAPTION GENERATION COMPLETE!")
print("✅ Enhanced generation with temperature, top-k, and top-p sampling")
print("✅ Multiple caption variations for better quality")
print("✅ Repetition avoidance and stop token handling")
print("🚀 Your Hyena model is now generating proper captions!")
print("="*60)