#!/usr/bin/env python3
"""
🚀 ENHANCED DEPLOYMENT SERVER
Production-ready Hyena Image Captioning with API endpoints
"""

import sys, importlib
if 'models.captioner' in sys.modules:
    importlib.reload(sys.modules['models.captioner'])

from flask import Flask, render_template, request, url_for, jsonify, send_from_directory
from transformers import BertTokenizerFast
from PIL import Image
import torch
from torchvision import transforms
import os
import base64
import io
import time
from datetime import datetime
from utils import load_checkpoint
from models.captioner import VisionEncoderViT, HyenaCaptioner

# ---------------------------------------------------------
# Enhanced Flask App Configuration
# ---------------------------------------------------------
app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB max file size
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 Starting Hyena Captioning Server on {device}")

# ---------------------------------------------------------
# Model Setup
# ---------------------------------------------------------
tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

d_model = 512
layers = 10  # Premium model has 10 layers
hyena_kernel = 9
vocab_size = tokenizer.vocab_size

# Create encoder
encoder = VisionEncoderViT(pretrained=True, proj_dim=d_model)
encoder.proj = torch.nn.Linear(768, d_model)

# Create premium decoder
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

    def generate(self, img_feats, tokenizer, max_len=30, device=None):
        if device is None:
            device = next(self.decoder.parameters()).device
        return self.decoder.generate(img_feats, tokenizer, max_len=max_len, device=device)

model = ModelWrapper(encoder, decoder).to(device)

# ---------------------------------------------------------
# Load Premium Checkpoint
# ---------------------------------------------------------
print("🔹 Loading premium trained model...")
try:
    checkpoint_path = "premium_best_model.pt"
    if os.path.exists(checkpoint_path):
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model.load_state_dict(checkpoint['model_state_dict'])
        print(f"✅ Premium model loaded successfully!")
        print(f"📊 Trained epochs: {checkpoint.get('epoch', 'unknown')}")
        print(f"📈 Best loss: {checkpoint.get('loss', 'unknown'):.4f}")
        model_info = {
            'loaded': True,
            'checkpoint': checkpoint_path,
            'epoch': checkpoint.get('epoch', 'unknown'),
            'loss': checkpoint.get('loss', 'unknown'),
            'parameters': '242M'
        }
    else:
        print("⚠️ Premium model not found - using untrained model")
        model_info = {'loaded': False, 'error': 'No checkpoint found'}
except Exception as e:
    print(f"❌ Model loading failed: {e}")
    model_info = {'loaded': False, 'error': str(e)}

# ---------------------------------------------------------
# Image Transform
# ---------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ---------------------------------------------------------
# Helper Functions
# ---------------------------------------------------------
def process_image(image_data, is_base64=False):
    """Process image for caption generation"""
    try:
        if is_base64:
            # Decode base64 image
            img_data = base64.b64decode(image_data.split(',')[1])
            img = Image.open(io.BytesIO(img_data)).convert("RGB")
        else:
            img = Image.open(image_data).convert("RGB")
        
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        model.eval()
        with torch.no_grad():
            img_feats = model.encoder(img_tensor)
            captions = model.decoder.generate(img_feats, tokenizer, max_len=30, device=device)
            caption = captions[0] if captions else "No caption generated"
            
            if not caption.strip():
                caption = "Unable to generate meaningful caption"
        
        return caption, True, None
    
    except Exception as e:
        return None, False, str(e)

# ---------------------------------------------------------
# Web Routes
# ---------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    """Main web interface"""
    caption, image_url = None, None

    if request.method == "POST":
        file = request.files.get("file")
        if file and file.filename:
            # Save uploaded file
            filename = f"{int(time.time())}_{file.filename}"
            path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
            file.save(path)
            image_url = url_for("static", filename=f"uploads/{filename}")

            # Generate caption
            caption, success, error = process_image(path)
            if not success:
                caption = f"Error: {error}"

            print(f"📝 Generated: {caption}")

    return render_template("index.html", caption=caption, image_url=image_url)

# ---------------------------------------------------------
# API Routes
# ---------------------------------------------------------
@app.route("/api/caption", methods=["POST"])
def api_caption():
    """API endpoint for caption generation"""
    try:
        if 'image' in request.files:
            # File upload
            file = request.files['image']
            if not file.filename:
                return jsonify({'error': 'No file provided'}), 400
            
            caption, success, error = process_image(file)
            
        elif 'image_base64' in request.json:
            # Base64 image
            image_data = request.json['image_base64']
            caption, success, error = process_image(image_data, is_base64=True)
            
        else:
            return jsonify({'error': 'No image data provided'}), 400
        
        if success:
            return jsonify({
                'caption': caption,
                'timestamp': datetime.now().isoformat(),
                'model_info': model_info
            })
        else:
            return jsonify({'error': error}), 500
            
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route("/api/health")
def api_health():
    """Health check endpoint"""
    return jsonify({
        'status': 'healthy',
        'model_loaded': model_info.get('loaded', False),
        'device': device,
        'timestamp': datetime.now().isoformat()
    })

@app.route("/api/model-info")
def api_model_info():
    """Model information endpoint"""
    return jsonify({
        'architecture': 'ViT + Hyena Decoder',
        'parameters': '242M',
        'device': device,
        **model_info
    })

# ---------------------------------------------------------
# Static Files
# ---------------------------------------------------------
@app.route('/favicon.ico')
def favicon():
    return send_from_directory(os.path.join(app.root_path, 'static'), 'favicon.ico', mimetype='image/vnd.microsoft.icon')

# ---------------------------------------------------------
# Error Handlers
# ---------------------------------------------------------
@app.errorhandler(413)
def too_large(e):
    return jsonify({'error': 'File too large. Maximum size is 16MB.'}), 413

@app.errorhandler(500)
def internal_error(e):
    return jsonify({'error': 'Internal server error'}), 500

# ---------------------------------------------------------
# Startup Information
# ---------------------------------------------------------
def print_startup_info():
    """Print server startup information"""
    print("\n" + "="*60)
    print("🦊 HYENA IMAGE CAPTIONING SERVER")
    print("="*60)
    print(f"🚀 Server ready on: http://localhost:5000")
    print(f"🔧 Device: {device}")
    print(f"📊 Model: {'Loaded' if model_info.get('loaded') else 'Not loaded'}")
    print(f"🧠 Architecture: ViT + Hyena (242M params)")
    print("\n📍 Available endpoints:")
    print("   🌐 Web Interface: http://localhost:5000")
    print("   🔌 API Caption: POST /api/caption")
    print("   ❤️  Health Check: GET /api/health")
    print("   ℹ️  Model Info: GET /api/model-info")
    print("="*60)

if __name__ == "__main__":
    print_startup_info()
    
    # Start server
    app.run(
        host="0.0.0.0", 
        port=5000, 
        debug=False,
        threaded=True
    )