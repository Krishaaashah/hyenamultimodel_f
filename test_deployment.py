#!/usr/bin/env python3
"""
🚀 Test Deployment - Quick verification that everything works
"""

import torch
import os
from PIL import Image
from torchvision import transforms
from transformers import BertTokenizerFast
from models.captioner import VisionEncoderViT, HyenaCaptioner

def test_deployment():
    print("🧪 TESTING DEPLOYMENT SETUP")
    print("=" * 50)
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"📍 Device: {device}")
    
    # Initialize components
    print("🔧 Initializing model components...")
    tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
    
    d_model = 512
    layers = 3
    hyena_kernel = 9
    vocab_size = tokenizer.vocab_size
    
    # Create model components
    encoder = VisionEncoderViT(pretrained=True, proj_dim=d_model)
    decoder = HyenaCaptioner(
        vocab_size=vocab_size,
        d_model=d_model,
        n_layers=layers,
        hyena_kernel=hyena_kernel,
        pad_token_id=tokenizer.pad_token_id
    )
    
    # Model wrapper
    class ModelWrapper(torch.nn.Module):
        def __init__(self, encoder, decoder):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder

        def forward(self, images, input_ids):
            img_feats = self.encoder(images)
            return self.decoder(img_feats, input_ids)

    model = ModelWrapper(encoder, decoder).to(device)
    
    # Load checkpoint if available
    print("📂 Loading checkpoint...")
    checkpoint_path = "premium_best_model.pt"
    if os.path.exists(checkpoint_path):
        try:
            checkpoint = torch.load(checkpoint_path, map_location=device)
            model.load_state_dict(checkpoint['model_state_dict'])
            print(f"✅ Model loaded successfully!")
            print(f"📊 Epoch: {checkpoint.get('epoch', 'unknown')}")
            print(f"📈 Loss: {checkpoint.get('loss', 'unknown')}")
        except Exception as e:
            print(f"⚠️ Checkpoint load failed: {e}")
    else:
        print("⚠️ No checkpoint found - using untrained model")
    
    # Test image processing
    print("\n🖼️ Testing image processing...")
    
    # Image transform with normalization
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Create test image if none available
    test_image_created = False
    test_image_path = "test_image.jpg"
    
    # Look for test images
    test_dirs = ['data/coco/val2017', 'static/uploads', '.']
    test_image = None
    
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            for ext in ['*.jpg', '*.jpeg', '*.png']:
                import glob
                images = glob.glob(os.path.join(test_dir, ext))
                if images:
                    test_image = images[0]
                    break
            if test_image:
                break
    
    if not test_image:
        # Create a simple test image
        print("📸 Creating test image...")
        test_img = Image.new('RGB', (224, 224), color='lightblue')
        from PIL import ImageDraw
        draw = ImageDraw.Draw(test_img)
        draw.text((50, 100), "TEST IMAGE", fill='black')
        test_img.save(test_image_path)
        test_image = test_image_path
        test_image_created = True
        print(f"✅ Test image created: {test_image_path}")
    
    print(f"🖼️ Using test image: {test_image}")
    
    try:
        # Load and process image
        print("🔄 Processing image...")
        img = Image.open(test_image).convert("RGB")
        print(f"📏 Image size: {img.size}")
        
        img_tensor = transform(img).unsqueeze(0).to(device)
        print(f"🔄 Tensor shape: {img_tensor.shape}, dtype: {img_tensor.dtype}")
        
        # Test model inference
        print("🧠 Testing model inference...")
        model.eval()
        with torch.no_grad():
            # Extract features
            img_feats = model.encoder(img_tensor)
            print(f"✅ Features extracted: {img_feats.shape}")
            
            # Generate caption
            captions = model.decoder.generate(
                img_feats, 
                tokenizer, 
                max_len=20, 
                device=device,
                temperature=0.7
            )
            
            caption = captions[0] if captions else "No caption generated"
            print(f"📝 Generated Caption: '{caption}'")
    
    except Exception as e:
        print(f"❌ Error during testing: {e}")
        import traceback
        traceback.print_exc()
    
    # Clean up test image if created
    if test_image_created and os.path.exists(test_image_path):
        os.remove(test_image_path)
        print(f"🗑️ Cleaned up test image")
    
    print("\n🎉 DEPLOYMENT TEST COMPLETE!")
    print("=" * 50)
    print("✅ If no errors above, your deployment is ready!")
    print("🚀 You can now run: python app.py")

if __name__ == "__main__":
    test_deployment()