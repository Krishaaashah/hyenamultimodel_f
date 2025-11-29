#!/usr/bin/env python3
"""
🧪 PREMIUM MODEL TEST
Verify the model loads and generates captions correctly
"""

import torch
import torch.nn as nn
from PIL import Image
import os
import sys
from torchvision import transforms
from transformers import GPT2TokenizerFast
import glob

# Add models to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))
from captioner import VisionEncoderViT, HyenaCaptioner

# EXACT TRAINING ARCHITECTURE
class PremiumQualityCaptioner(nn.Module):
    """EXACT SAME class as used in training"""
    def __init__(self, vocab_size, d_model=768, n_layers=10, hyena_kernel=13):
        super().__init__()
        print("🏆 Loading PREMIUM QUALITY architecture...")
        
        # Premium ViT encoder (same as training)
        self.vit_encoder = VisionEncoderViT(pretrained=True, proj_dim=d_model)
        
        # Premium Hyena decoder (same as training)  
        self.hyena_decoder = HyenaCaptioner(
            vocab_size=vocab_size,
            d_model=d_model,
            n_layers=n_layers,
            hyena_kernel=hyena_kernel
        )
        
        # Quality enhancement layer (same as training)
        self.quality_enhancer = nn.Sequential(
            nn.Linear(d_model, d_model * 2),
            nn.ReLU(),
            nn.Dropout(0.1),
            nn.Linear(d_model * 2, d_model),
            nn.LayerNorm(d_model)
        )
        
        print("✅ PREMIUM QUALITY architecture ready")
    
    def forward(self, images, input_ids):
        """Premium quality forward pass (same as training)"""
        # Enhanced ViT features
        img_features = self.vit_encoder(images)  # (B, 1, d_model)
        
        # Quality enhancement
        enhanced_features = self.quality_enhancer(img_features)
        
        # Premium Hyena decoder
        logits = self.hyena_decoder(enhanced_features, input_ids)
        return logits
    
    def generate(self, images, tokenizer, max_len=30, device="cuda", temperature=0.7):
        """Premium quality generation (same as training)"""
        self.eval()
        with torch.no_grad():
            # Enhanced feature extraction
            img_features = self.vit_encoder(images)
            enhanced_features = self.quality_enhancer(img_features)
            
            # Advanced generation
            return self.hyena_decoder.generate(
                enhanced_features, tokenizer, max_len, device, temperature
            )

def test_premium_model():
    """Test the premium model"""
    print("🧪 TESTING PREMIUM MODEL")
    print("=" * 50)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 Device: {device}")
    
    # Load tokenizer (same as training)
    print("🔤 Loading GPT-2 tokenizer...")
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token  # Set pad token
    vocab_size = len(tokenizer)
    print(f"✅ Tokenizer loaded, vocab_size={vocab_size}")
    
    # Create model with EXACT same architecture as training
    print("🏗️ Creating premium model...")
    model = PremiumQualityCaptioner(
        vocab_size=vocab_size,
        d_model=768,  # Same as training
        n_layers=10,  # Same as training
        hyena_kernel=13  # Same as training
    ).to(device)
    
    # Load checkpoint
    checkpoint_path = 'premium_best_model.pt'
    if not os.path.exists(checkpoint_path):
        print(f"❌ Model checkpoint not found: {checkpoint_path}")
        return
    
    print(f"📂 Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Load state dict
    print("🔗 Loading model weights...")
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Model loaded successfully!")
    print(f"📊 Training loss: {checkpoint['loss']:.4f}")
    print(f"📅 Epoch: {checkpoint['epoch']}")
    
    # Image preprocessing
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Find test images
    test_dirs = ['data/coco/val2017', 'data/coco/train2017', '.']
    test_images = []
    
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            patterns = ['*.jpg', '*.jpeg', '*.png']
            for pattern in patterns:
                images = glob.glob(os.path.join(test_dir, pattern))
                test_images.extend(images[:3])  # Get 3 images
            if test_images:
                break
    
    if not test_images:
        print("❌ No test images found!")
        return
    
    print(f"\n🖼️ Testing with {len(test_images)} images...")
    
    # Test caption generation
    for i, img_path in enumerate(test_images, 1):
        try:
            print(f"\n📸 Image {i}: {os.path.basename(img_path)}")
            
            # Load and preprocess image
            image = Image.open(img_path)
            if image.mode != 'RGB':
                image = image.convert('RGB')
            
            image_tensor = transform(image).unsqueeze(0).to(device)
            print(f"   Image tensor shape: {image_tensor.shape}")
            
            # Generate caption
            print("   🧠 Generating caption...")
            captions = model.generate(
                image_tensor,
                tokenizer,
                max_len=25,
                device=device,
                temperature=0.8
            )
            
            caption = captions[0] if captions else "No caption generated"
            print(f"   💬 Caption: \"{caption}\"")
            
            # Quick quality check
            if len(caption) > 5 and not caption.startswith("Error"):
                print("   ✅ Quality: Good")
            else:
                print("   ⚠️ Quality: Poor")
                
        except Exception as e:
            print(f"   ❌ Error: {e}")
            import traceback
            traceback.print_exc()
    
    print(f"\n🎉 Testing complete!")

if __name__ == "__main__":
    test_premium_model()