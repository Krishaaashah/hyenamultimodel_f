#!/usr/bin/env python3
"""
🚀 FIXED DEPLOYMENT APP
Uses EXACT same architecture as training - guaranteed to work!
"""

import os
import torch
import torch.nn as nn
from flask import Flask, render_template, request, jsonify
from PIL import Image
import io
import base64
from torchvision import transforms
from transformers import GPT2TokenizerFast
import traceback
import sys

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

# Flask app
app = Flask(__name__)

# Global variables for model and tokenizer
model = None
tokenizer = None
device = None
transform = None

def load_model():
    """Load the trained premium model"""
    global model, tokenizer, device, transform
    
    print("🚀 LOADING PREMIUM TRAINED MODEL")
    print("=" * 50)
    
    # Device setup
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"🔧 Device: {device}")
    
    # Load tokenizer (same as training)
    tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
    tokenizer.pad_token = tokenizer.eos_token  # Set pad token
    vocab_size = len(tokenizer)
    print(f"🔤 Tokenizer: GPT-2, vocab_size={vocab_size}")
    
    # Create model with EXACT same architecture as training
    model = PremiumQualityCaptioner(
        vocab_size=vocab_size,
        d_model=768,  # Same as training
        n_layers=10,  # Same as training
        hyena_kernel=13  # Same as training
    ).to(device)
    
    # Load checkpoint
    checkpoint_path = 'premium_best_model.pt'
    if not os.path.exists(checkpoint_path):
        raise FileNotFoundError(f"Model checkpoint not found: {checkpoint_path}")
    
    print(f"📂 Loading checkpoint: {checkpoint_path}")
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    
    # Load state dict (keys should match exactly now)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    
    print(f"✅ Model loaded successfully!")
    print(f"📊 Training loss: {checkpoint['loss']:.4f}")
    print(f"📅 Epoch: {checkpoint['epoch']}")
    print(f"🏆 Ready for premium caption generation!")
    
    # Image preprocessing (same as training)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])

def generate_caption(image):
    """Generate caption for image"""
    try:
        # Preprocess image
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        # Generate caption using the exact same method as training
        captions = model.generate(
            image_tensor,
            tokenizer,
            max_len=25,
            device=device,
            temperature=0.8
        )
        
        return captions[0] if captions else "Unable to generate caption"
        
    except Exception as e:
        print(f"❌ Caption generation error: {e}")
        traceback.print_exc()
        return f"Error: {str(e)}"

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/caption', methods=['POST'])
def caption_image():
    """Caption an uploaded image"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400
        
        # Load and process image
        image = Image.open(file.stream)
        caption = generate_caption(image)
        
        # Convert image to base64 for display
        img_buffer = io.BytesIO()
        if image.mode != 'RGB':
            image = image.convert('RGB')
        image.save(img_buffer, format='JPEG', quality=85)
        img_str = base64.b64encode(img_buffer.getvalue()).decode()
        
        return jsonify({
            'caption': caption,
            'image': f'data:image/jpeg;base64,{img_str}'
        })
        
    except Exception as e:
        print(f"❌ Error processing request: {e}")
        traceback.print_exc()
        return jsonify({'error': str(e)}), 500

@app.route('/api/caption', methods=['POST'])
def api_caption():
    """API endpoint for caption generation"""
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Decode base64 image
        image_data = base64.b64decode(data['image'].split(',')[1])
        image = Image.open(io.BytesIO(image_data))
        
        caption = generate_caption(image)
        
        return jsonify({'caption': caption})
        
    except Exception as e:
        print(f"❌ API error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model is not None,
        'device': str(device),
        'model_type': 'Premium Quality Hyena Captioner'
    })

if __name__ == '__main__':
    try:
        print("🚀 PREMIUM HYENA DEPLOYMENT SERVER")
        print("=" * 60)
        
        # Load the model
        load_model()
        
        print("\n🌐 Starting Flask server...")
        print("📱 Web interface: http://localhost:5000")
        print("🔌 API endpoint: http://localhost:5000/api/caption")
        print("💊 Health check: http://localhost:5000/health")
        
        app.run(host='0.0.0.0', port=5000, debug=False)
        
    except Exception as e:
        print(f"❌ Deployment failed: {e}")
        traceback.print_exc()