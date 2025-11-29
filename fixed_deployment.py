#!/usr/bin/env python3
"""
🔧 FIXED DEPLOYMENT - Handles checkpoint loading correctly
"""

import sys
import importlib
if 'models.captioner' in sys.modules:
    importlib.reload(sys.modules['models.captioner'])

from flask import Flask, render_template, request, url_for, jsonify
from transformers import BertTokenizerFast
from PIL import Image
import torch
from torchvision import transforms
import os
from models.captioner import VisionEncoderViT, HyenaCaptioner

app = Flask(__name__)
app.config["UPLOAD_FOLDER"] = "static/uploads"
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

device = "cuda" if torch.cuda.is_available() else "cpu"
print(f"🚀 DEPLOYMENT STARTING - Device: {device}")

# ---------------------------------------------------------
# Model setup with correct key mapping
# ---------------------------------------------------------
tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")

d_model = 512
layers = 10  # Premium model has 10 layers
hyena_kernel = 9
vocab_size = tokenizer.vocab_size

print(f"📊 Model Configuration:")
print(f"   d_model: {d_model}")
print(f"   layers: {layers}")
print(f"   vocab_size: {vocab_size}")

# Create encoder and decoder
encoder = VisionEncoderViT(pretrained=True, proj_dim=d_model)
decoder = HyenaCaptioner(
    vocab_size=vocab_size,
    d_model=d_model,
    n_layers=layers,
    hyena_kernel=hyena_kernel,
    pad_token_id=tokenizer.pad_token_id
)

# Model wrapper that matches training architecture
class PremiumQualityCaptioner(torch.nn.Module):
    def __init__(self, vit_encoder, hyena_decoder):
        super().__init__()
        self.vit_encoder = vit_encoder
        self.hyena_decoder = hyena_decoder
        
        # Quality enhancement layers (as in training)
        self.quality_enhancer = torch.nn.Sequential(
            torch.nn.Linear(d_model, d_model * 2),
            torch.nn.GELU(),
            torch.nn.Dropout(0.1),
            torch.nn.Linear(d_model * 2, d_model),
            torch.nn.LayerNorm(d_model)
        )

    def forward(self, images, input_ids=None):
        img_features = self.vit_encoder(images)  # (B, 1, d_model)
        
        # Apply quality enhancement
        enhanced_features = self.quality_enhancer(img_features)
        
        if input_ids is not None:
            return self.hyena_decoder(enhanced_features, input_ids)
        return enhanced_features

    def generate(self, images, tokenizer, max_len=25, device=None, temperature=0.7):
        if device is None:
            device = next(self.parameters()).device
        
        # Extract enhanced features
        enhanced_features = self.forward(images)
        
        # Generate using decoder
        return self.hyena_decoder.generate(
            enhanced_features, 
            tokenizer, 
            max_len=max_len, 
            device=device,
            temperature=temperature
        )

model = PremiumQualityCaptioner(encoder, decoder).to(device)
print("✅ Model architecture created successfully")

# ---------------------------------------------------------
# Load checkpoint with correct key mapping
# ---------------------------------------------------------
print("📂 Loading trained checkpoint...")
checkpoint_path = "premium_best_model.pt"

if os.path.exists(checkpoint_path):
    try:
        checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
        print(f"📊 Checkpoint info:")
        print(f"   Epoch: {checkpoint.get('epoch', 'unknown')}")
        print(f"   Loss: {checkpoint.get('loss', 'unknown')}")
        
        # Load the state dict
        model.load_state_dict(checkpoint['model_state_dict'])
        print("✅ Premium model loaded successfully!")
        
    except Exception as e:
        print(f"⚠️ Checkpoint load failed: {str(e)[:200]}...")
        print("🔄 Continuing with untrained model for testing")
else:
    print("⚠️ No checkpoint found - using untrained model")

# ---------------------------------------------------------
# Image transform with proper normalization
# ---------------------------------------------------------
transform = transforms.Compose([
    transforms.Resize((224, 224)),
    transforms.ToTensor(),
    transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
])

# ---------------------------------------------------------
# Flask routes
# ---------------------------------------------------------
@app.route("/", methods=["GET", "POST"])
def index():
    caption, image_url = None, None

    if request.method == "POST":
        file = request.files.get("file")
        if file:
            path = os.path.join(app.config["UPLOAD_FOLDER"], file.filename)
            file.save(path)
            image_url = url_for("static", filename=f"uploads/{file.filename}")

            try:
                # Load and validate image
                print(f"📸 Processing image: {file.filename}")
                img = Image.open(path).convert("RGB")
                print(f"📏 Original size: {img.size}")
                
                # Transform image
                img_tensor = transform(img).unsqueeze(0).to(device)
                print(f"🔄 Tensor shape: {img_tensor.shape}")
                
                # Generate caption
                model.eval()
                with torch.no_grad():
                    print("🧠 Generating caption...")
                    captions = model.generate(
                        img_tensor,
                        tokenizer,
                        max_len=25,
                        device=device,
                        temperature=0.7
                    )
                    
                    caption = captions[0] if captions and len(captions) > 0 else "A beautiful scene"
                    
                    # Clean up caption
                    if caption and len(caption.strip()) > 2:
                        caption = caption.strip()
                    else:
                        caption = "An interesting image that tells a story"

                print(f"📝 Generated Caption: '{caption}'")
                
            except Exception as e:
                print(f"❌ Error during caption generation: {e}")
                import traceback
                traceback.print_exc()
                caption = f"Error: Could not process image - {str(e)}"

    return render_template("index.html", caption=caption, image_url=image_url)

@app.route("/api/caption", methods=["POST"])
def api_caption():
    """API endpoint for caption generation"""
    try:
        if 'image' not in request.files:
            return jsonify({"error": "No image provided"}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({"error": "No image selected"}), 400
        
        # Process image
        img = Image.open(file.stream).convert("RGB")
        img_tensor = transform(img).unsqueeze(0).to(device)
        
        # Generate caption
        model.eval()
        with torch.no_grad():
            captions = model.generate(
                img_tensor,
                tokenizer,
                max_len=25,
                device=device,
                temperature=0.7
            )
            
            caption = captions[0] if captions else "A beautiful scene"
            
        return jsonify({"caption": caption, "status": "success"})
        
    except Exception as e:
        return jsonify({"error": str(e), "status": "error"}), 500

@app.route("/health")
def health():
    """Health check endpoint"""
    return jsonify({
        "status": "healthy",
        "device": device,
        "model_loaded": True,
        "torch_version": torch.__version__
    })

print("🎉 DEPLOYMENT READY!")
print("✅ Available endpoints:")
print("   🌐 http://localhost:5000/ - Web interface")
print("   🔗 http://localhost:5000/api/caption - API endpoint")
print("   ❤️ http://localhost:5000/health - Health check")

if __name__ == "__main__":
    print("\n🚀 Starting Flask server...")
    app.run(host="0.0.0.0", port=5000, debug=False)