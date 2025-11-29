#!/usr/bin/env python3
"""
🎯 TEST YOUR PREMIUM MODEL - Generate Amazing Captions!
Test the trained model and see the quality results
"""

import torch
import torch.nn as nn
from torchvision import transforms
from PIL import Image
import os
import sys
from transformers import GPT2TokenizerFast
import matplotlib.pyplot as plt
import numpy as np

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.captioner import HyenaCaptioner, VisionEncoderViT

class PremiumQualityCaptioner(nn.Module):
    """Same architecture as training"""
    
    def __init__(self, tokenizer, d_model=768):
        super().__init__()
        self.vit_encoder = VisionEncoderViT(pretrained=True, proj_dim=d_model)
        
        self.hyena_decoder = HyenaCaptioner(
            vocab_size=len(tokenizer),
            d_model=d_model,
            n_layers=10,
            hyena_kernel=13,
            pad_token_id=tokenizer.pad_token_id
        )
        
        self.quality_enhancer = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model)
        )
    
    def forward(self, images, input_ids):
        img_features = self.vit_encoder(images)
        enhanced_features = self.quality_enhancer(img_features)
        logits = self.hyena_decoder(enhanced_features, input_ids)
        return logits
    
    def generate(self, images, tokenizer, max_len=30, device="cuda", temperature=0.7):
        """Fixed generation method"""
        self.eval()
        with torch.no_grad():
            img_features = self.vit_encoder(images)
            enhanced_features = self.quality_enhancer(img_features)
            
            # Fixed generation logic
            batch_size = images.size(0)
            generated_captions = []
            
            for b in range(batch_size):
                # Use BOS token instead of CLS
                current_ids = torch.tensor([[tokenizer.bos_token_id or tokenizer.eos_token_id]], device=device)
                
                for step in range(max_len):
                    # Forward pass
                    single_img_feat = enhanced_features[b:b+1]  # (1, 1, d_model)
                    logits = self.hyena_decoder(single_img_feat, current_ids)  # (1, seq_len, vocab_size)
                    
                    # Get next token
                    next_token_logits = logits[0, -1, :] / temperature  # (vocab_size,)
                    probs = torch.softmax(next_token_logits, dim=-1)
                    
                    # Sample from top-k
                    top_k = 50
                    top_k_probs, top_k_indices = torch.topk(probs, top_k)
                    sampled_idx = torch.multinomial(top_k_probs, 1)
                    next_token_id = top_k_indices[sampled_idx].unsqueeze(0)  # (1, 1)
                    
                    # Stop if EOS
                    if next_token_id.item() == tokenizer.eos_token_id:
                        break
                    
                    # Add to sequence
                    current_ids = torch.cat([current_ids, next_token_id], dim=1)
                
                # Decode generated sequence
                generated_tokens = current_ids[0, 1:].cpu().numpy()  # Skip BOS
                caption = tokenizer.decode(generated_tokens, skip_special_tokens=True)
                generated_captions.append(caption)
            
            return generated_captions

def load_model():
    """Load the trained premium model"""
    print("🏆 Loading your PREMIUM trained model...")
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load tokenizer
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token
    
    # Create model
    model = PremiumQualityCaptioner(tokenizer=tokenizer, d_model=768)
    model.to(device)
    
    # Load trained weights
    try:
        checkpoint = torch.load('premium_best_model.pt', map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Model loaded successfully!")
        print(f"✅ Training loss: {checkpoint.get('loss', 'N/A'):.4f}")
        print(f"✅ Training epochs: {checkpoint.get('epoch', 'N/A')}")
        print(f"✅ Training steps: {checkpoint.get('step', 'N/A'):,}")
        
        return model, tokenizer, device
        
    except FileNotFoundError:
        print("❌ premium_best_model.pt not found!")
        print("Looking for other model files...")
        
        # Try other model files
        import glob
        model_files = glob.glob("premium_*.pt")
        if model_files:
            latest_model = sorted(model_files)[-1]
            print(f"📁 Found: {latest_model}")
            checkpoint = torch.load(latest_model, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ Loaded {latest_model}")
            return model, tokenizer, device
        else:
            print("❌ No premium model files found!")
            return None, None, None

def preprocess_image(image_path):
    """Preprocess image for the model"""
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], 
                           std=[0.229, 0.224, 0.225])
    ])
    
    image = Image.open(image_path).convert('RGB')
    image_tensor = transform(image).unsqueeze(0)
    return image, image_tensor

def test_model_with_samples():
    """Test the model with sample images"""
    print("\n🧪 TESTING YOUR PREMIUM MODEL")
    print("=" * 50)
    
    # Load model
    model, tokenizer, device = load_model()
    if model is None:
        return
    
    model.eval()
    
    # Look for test images
    test_dirs = [
        'data/coco/val2017',
        'data/coco/train2017',
        'test_images',
        '.'
    ]
    
    test_images = []
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                import glob
                images = glob.glob(os.path.join(test_dir, ext))
                test_images.extend(images[:5])  # Max 5 from each dir
            if test_images:
                break
    
    if not test_images:
        print("❌ No test images found!")
        print("Please add some .jpg or .png images to test")
        return
    
    print(f"📸 Found {len(test_images)} test images")
    
    # Test each image
    results = []
    for i, img_path in enumerate(test_images[:10]):  # Test max 10 images
        try:
            print(f"\n📸 Testing image {i+1}: {os.path.basename(img_path)}")
            
            # Load and preprocess image
            image, image_tensor = preprocess_image(img_path)
            image_tensor = image_tensor.to(device)
            
            # Generate captions with different temperatures
            temperatures = [0.3, 0.7, 1.0]
            captions = []
            
            for temp in temperatures:
                try:
                    generated = model.generate(
                        image_tensor, 
                        tokenizer, 
                        max_len=25, 
                        device=device, 
                        temperature=temp
                    )
                    
                    if generated and len(generated) > 0:
                        caption = generated[0] if isinstance(generated, list) else str(generated)
                        caption = caption.strip()
                        if not caption:
                            caption = "No caption generated"
                    else:
                        caption = "Generation failed"
                    
                    captions.append(caption)
                    print(f"  T={temp}: {caption}")
                    
                except Exception as gen_error:
                    caption = f"Generation error: {str(gen_error)}"
                    captions.append(caption)
                    print(f"  T={temp}: {caption}")
            
            results.append({
                'image_path': img_path,
                'captions': captions
            })
            
        except Exception as e:
            print(f"⚠️ Error with {img_path}: {e}")
            continue
    
    # Save results
    print(f"\n💾 Saving results...")
    with open('caption_test_results.txt', 'w', encoding='utf-8') as f:
        f.write("PREMIUM MODEL CAPTION RESULTS\n")
        f.write("=" * 50 + "\n\n")
        
        for result in results:
            f.write(f"Image: {result['image_path']}\n")
            for i, caption in enumerate(result['captions']):
                temp = [0.3, 0.7, 1.0][i]
                f.write(f"  T={temp}: {caption}\n")
            f.write("\n")
    
    print(f"✅ Results saved to 'caption_test_results.txt'")
    print(f"🏆 Your model generated {len(results)} captions!")

def evaluate_on_validation():
    """Evaluate on COCO validation set"""
    print("\n📊 VALIDATION EVALUATION")
    print("=" * 40)
    
    model, tokenizer, device = load_model()
    if model is None:
        return
    
    # Load validation dataset
    try:
        from data.coco_dataset import CocoCaptionDataset
        from torch.utils.data import DataLoader
        
        val_dataset = CocoCaptionDataset(
            img_root='data/coco/val2017',
            ann_file='data/coco/annotations/captions_val2017.json',
            tokenizer=tokenizer,
            max_len=77
        )
        
        val_loader = DataLoader(val_dataset, batch_size=1, shuffle=True)
        
        print(f"📊 Evaluating on {len(val_dataset)} validation samples...")
        
        # Test 20 random samples
        model.eval()
        for i, (images, input_ids, _) in enumerate(val_loader):
            if i >= 20:  # Test 20 samples
                break
                
            images = images.to(device)
            
            # Generate caption
            generated = model.generate(images, tokenizer, max_len=25, device=device)
            
            if isinstance(generated, list):
                caption = generated[0]
            else:
                caption = tokenizer.decode(generated[0], skip_special_tokens=True)
            
            # Get ground truth
            gt_caption = tokenizer.decode(input_ids[0], skip_special_tokens=True)
            
            print(f"\n📸 Sample {i+1}:")
            print(f"  🎯 Generated: {caption}")
            print(f"  ✅ Ground truth: {gt_caption}")
            
    except Exception as e:
        print(f"⚠️ Validation evaluation error: {e}")

def main():
    print("🏆 PREMIUM MODEL TESTING SUITE")
    print("Testing your trained model with loss 4.6613")
    print("=" * 60)
    
    # Test with sample images
    test_model_with_samples()
    
    # Evaluate on validation
    evaluate_on_validation()
    
    print("\n🎉 TESTING COMPLETE!")
    print("✅ Check 'caption_test_results.txt' for detailed results")
    print("🏆 Your premium model is ready for presentation!")

if __name__ == "__main__":
    main()