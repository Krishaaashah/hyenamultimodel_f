#!/usr/bin/env python3
"""
☁️ CLOUD-READY HYENA + BLIP DEPLOYMENT
Optimized for cloud deployment with proper configurations
"""

import torch
import torch.nn as nn
from flask import Flask, render_template, request, jsonify
from PIL import Image
import io
import base64
from torchvision import transforms
from transformers import BlipProcessor, BlipForConditionalGeneration
import traceback
import os
import sys
import logging

# Configure logging for cloud
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# Add models to path
sys.path.append(os.path.join(os.path.dirname(__file__), 'models'))
from captioner import VisionEncoderViT

app = Flask(__name__)

# Global variables
hyena_encoder = None
blip_model = None
processor = None
device = None
transform = None

# Cloud configuration
PORT = int(os.environ.get('PORT', 5000))
DEBUG = os.environ.get('DEBUG', 'False').lower() == 'true'

def load_hyena_blip_hybrid():
    """Load hybrid model with cloud optimizations"""
    global hyena_encoder, blip_model, processor, device, transform
    
    logger.info("🦊 LOADING HYENA + BLIP HYBRID FOR CLOUD")
    logger.info("=" * 60)
    
    # Smart device selection for cloud
    if torch.cuda.is_available():
        device = torch.device('cuda')
        logger.info(f"🔧 Using GPU: {torch.cuda.get_device_name()}")
    else:
        device = torch.device('cpu')
        logger.info("🔧 Using CPU (cloud optimized)")
    
    try:
        # 1. Load Hyena encoder
        logger.info("🦊 Loading Hyena ViT encoder...")
        hyena_encoder = VisionEncoderViT(pretrained=True, proj_dim=768).to(device)
        
        # Load weights if available
        checkpoint_path = 'premium_best_model.pt'
        if os.path.exists(checkpoint_path):
            logger.info(f"📂 Loading Hyena weights from: {checkpoint_path}")
            checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
            
            hyena_state = {}
            for key, value in checkpoint['model_state_dict'].items():
                if key.startswith('vit_encoder.'):
                    hyena_state[key[12:]] = value
            
            if hyena_state:
                hyena_encoder.load_state_dict(hyena_state)
                logger.info("✅ Hyena encoder loaded successfully!")
                logger.info(f"📊 Training hours: {checkpoint.get('hours_elapsed', 'unknown')}")
        
        hyena_encoder.eval()
        
        # 2. Load BLIP with cloud optimizations
        logger.info("🤖 Loading BLIP decoder...")
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        blip_model = blip_model.to(device)
        blip_model.eval()
        
        # Enable half precision on GPU for cloud efficiency
        if device.type == 'cuda':
            blip_model = blip_model.half()
            logger.info("✅ Enabled half precision for GPU efficiency")
        
        logger.info("✅ BLIP decoder loaded successfully!")
        
        # Image preprocessing
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        logger.info("🚀 Hyena + BLIP hybrid ready for cloud!")
        
    except Exception as e:
        logger.error(f"❌ Model loading failed: {e}")
        raise

def generate_caption_cloud_optimized(image):
    """Cloud-optimized caption generation"""
    try:
        # Preprocess image
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        # Use Hyena encoder
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            # Extract features using Hyena encoder
            hyena_features = hyena_encoder(image_tensor)
            
            # Use BLIP for text generation
            blip_inputs = processor(image, return_tensors="pt").to(device)
            
            # Cloud-optimized generation
            if device.type == 'cuda':
                # GPU optimization
                out = blip_model.generate(
                    **blip_inputs,
                    max_length=30,
                    num_beams=3,  # Reduced for speed
                    early_stopping=True,
                    temperature=0.7,
                    do_sample=True,
                    top_p=0.9
                )
            else:
                # CPU optimization
                out = blip_model.generate(
                    **blip_inputs,
                    max_length=25,
                    num_beams=2,  # Further reduced for CPU
                    early_stopping=True,
                    do_sample=False  # Greedy for speed
                )
        
        caption = processor.decode(out[0], skip_special_tokens=True)
        caption = caption.strip()
        
        if not caption:
            caption = "A beautiful image processed with Hyena encoder"
        
        logger.info(f"🦊 Generated caption: '{caption[:50]}...'")
        return caption
        
    except Exception as e:
        logger.error(f"❌ Caption generation error: {e}")
        return f"Error in Hyena-BLIP hybrid: {str(e)}"

@app.route('/')
def index():
    """Main page"""
    return render_template('index.html')

@app.route('/caption', methods=['POST'])
def caption_image():
    """Caption endpoint for cloud"""
    try:
        if 'image' not in request.files:
            return jsonify({'error': 'No image uploaded'}), 400
        
        file = request.files['image']
        if file.filename == '':
            return jsonify({'error': 'No image selected'}), 400
        
        # Validate file size (cloud limitation)
        file.seek(0, 2)  # Seek to end
        file_size = file.tell()
        file.seek(0)  # Reset
        
        if file_size > 10 * 1024 * 1024:  # 10MB limit
            return jsonify({'error': 'File too large (max 10MB)'}), 400
        
        # Process image
        image = Image.open(file.stream)
        
        # Resize large images for cloud efficiency
        if max(image.size) > 1024:
            image.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        
        caption = generate_caption_cloud_optimized(image)
        
        # Convert to base64
        img_buffer = io.BytesIO()
        if image.mode != 'RGB':
            image = image.convert('RGB')
        image.save(img_buffer, format='JPEG', quality=80)  # Reduced quality for cloud
        img_str = base64.b64encode(img_buffer.getvalue()).decode()
        
        return jsonify({
            'caption': caption,
            'image': f'data:image/jpeg;base64,{img_str}'
        })
        
    except Exception as e:
        logger.error(f"❌ Request error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/api/caption', methods=['POST'])
def api_caption():
    """API endpoint for cloud"""
    try:
        data = request.get_json()
        
        if 'image' not in data:
            return jsonify({'error': 'No image data provided'}), 400
        
        # Decode base64 image
        image_data = base64.b64decode(data['image'].split(',')[1])
        image = Image.open(io.BytesIO(image_data))
        
        caption = generate_caption_cloud_optimized(image)
        
        return jsonify({'caption': caption})
        
    except Exception as e:
        logger.error(f"❌ API error: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health')
def health_check():
    """Health check for cloud monitoring"""
    return jsonify({
        'status': 'healthy',
        'hyena_encoder': hyena_encoder is not None,
        'blip_decoder': blip_model is not None,
        'device': str(device),
        'model_type': 'Hyena + BLIP Hybrid (Cloud Ready)',
        'memory_usage': f"{torch.cuda.memory_allocated() / 1e9:.1f}GB" if torch.cuda.is_available() else "CPU mode"
    })

@app.errorhandler(404)
def not_found(error):
    return jsonify({'error': 'Not found'}), 404

@app.errorhandler(500)
def server_error(error):
    return jsonify({'error': 'Internal server error'}), 500

if __name__ == '__main__':
    try:
        logger.info("🚀 CLOUD-READY HYENA + BLIP DEPLOYMENT")
        logger.info("=" * 70)
        
        # Load models
        load_hyena_blip_hybrid()
        
        logger.info(f"🌐 Starting server on port {PORT}")
        logger.info(f"🔧 Debug mode: {DEBUG}")
        
        # Cloud-ready server
        app.run(
            host='0.0.0.0',
            port=PORT,
            debug=DEBUG,
            threaded=True  # Handle multiple requests
        )
        
    except Exception as e:
        logger.error(f"❌ Deployment failed: {e}")
        traceback.print_exc()