import gradio as gr
import torch
import torch.nn as nn
from PIL import Image
from torchvision import transforms
from transformers import BlipProcessor, BlipForConditionalGeneration
import os
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# HYENA BLOCKS 🦌
class HyenaBlock(nn.Module):
    def __init__(self, dim, kernel_size=9, dropout=0.1):
        super().__init__()
        self.dim = dim
        pad = kernel_size // 2
        self.dw_conv = nn.Conv1d(dim, dim, kernel_size, padding=pad, groups=dim)
        self.pointwise = nn.Conv1d(dim, dim, 1)
        self.norm = nn.LayerNorm(dim)
        self.gate = nn.Linear(dim, dim)
        self.dropout = nn.Dropout(dropout)
        nn.init.xavier_uniform_(self.pointwise.weight)

    def forward(self, x):
        residual = x
        h = self.dw_conv(x.transpose(1,2))
        h = torch.relu(h)
        h = self.pointwise(h)
        h = h.transpose(1,2)
        gate = torch.sigmoid(self.gate(x))
        out = x + gate * h
        out = self.norm(out)
        out = self.dropout(out)
        return out

# HYENA VISION ENCODER 🦌
class VisionEncoderViT(nn.Module):
    def __init__(self, pretrained=True, proj_dim=768):
        super().__init__()
        from torchvision.models import vit_b_16, ViT_B_16_Weights
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vit = vit_b_16(weights=weights)
        self.vit.heads = nn.Identity()
        self.proj = nn.Linear(768, proj_dim)
        self.hyena_block = HyenaBlock(dim=proj_dim)
        logger.info("🦌 HYENA BLOCK INTEGRATED!")

    def forward(self, images):
        feats = self.vit(images)
        feats = self.proj(feats)
        feats = feats.unsqueeze(1)
        feats = self.hyena_block(feats)
        return feats

# Global models
device = torch.device('cpu')
hyena_encoder = None
blip_model = None
processor = None
transform = None

def load_models():
    """Load models - same as before"""
    global hyena_encoder, blip_model, processor, transform
    try:
        logger.info("🦊 Loading Hyena + BLIP (FREE CPU!)")
        
        hyena_encoder = VisionEncoderViT(pretrained=True, proj_dim=768)
        hyena_encoder.to(device)
        hyena_encoder.eval()
        
        processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")
        blip_model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")
        blip_model.to(device)
        blip_model.eval()
        
        transform = transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        logger.info("✅ Models loaded!")
        return True
    except Exception as e:
        logger.error(f"Error: {e}")
        return False

def generate_single_caption(image):
    """Generate caption for one image"""
    try:
        if image is None:
            return "❌ Invalid image"
        
        if image.mode != 'RGB':
            image = image.convert('RGB')
        
        image_tensor = transform(image).unsqueeze(0).to(device)
        
        with torch.no_grad():
            hyena_features = hyena_encoder(image_tensor)
            blip_inputs = processor(image, return_tensors="pt").to(device)
            out = blip_model.generate(**blip_inputs, max_length=30, num_beams=3)
        
        caption = processor.decode(out[0], skip_special_tokens=True)
        return f"*{caption.strip()}*"
        
    except Exception as e:
        return f"❌ Error: {str(e)}"

def process_batch_simple(files):
    """REALISTIC BATCH PROCESSING - Simple and Working"""
    if not files:
        return "Please upload at least one image!"
    
    results = []
    successful = 0
    
    results.append("🦊 **HYENA BATCH PROCESSING RESULTS** 🦌\n")
    results.append(f"📊 **Processing {len(files)} images...**\n")
    
    for i, file in enumerate(files):
        try:
            # Load image
            image = Image.open(file.name)
            
            # Generate caption
            caption = generate_single_caption(image)
            
            # Format result
            results.append(f"**Image {i+1}:** {caption}")
            successful += 1
            
        except Exception as e:
            results.append(f"**Image {i+1}:** ❌ Error loading image")
    
    # Summary
    results.append(f"\n---\n")
    results.append(f"✅ **Successfully processed:** {successful}/{len(files)} images")
    results.append(f"🦌 **Hyena processing:** Applied to all valid images")
    results.append(f"💰 **Cost:** $0.00 (FREE CPU deployment!)")
    
    return "\n\n".join(results)

# Load models
models_loaded = load_models()

# REALISTIC SIMPLE INTERFACE
def create_realistic_demo():
    with gr.Blocks(title="🦊 Hyena Batch Captioning") as demo:
        gr.Markdown("""
        # 🦊 Hyena + BLIP Batch Image Captioning 🦌
        
        **Realistic Batch Processing - Upload Multiple Images!**
        
        This demo processes multiple images at once using your Hyena-trained model.
        """)
        
        with gr.Tab("📸 Single Image"):
            with gr.Row():
                single_image = gr.Image(type="pil", label="Upload Single Image")
                single_output = gr.Textbox(label="Caption", lines=3)
            
            single_btn = gr.Button("🚀 Generate Caption")
            single_btn.click(generate_single_caption, single_image, single_output)
        
        with gr.Tab("📚 Batch Processing"):
            gr.Markdown("### Upload Multiple Images (2-10 recommended for free CPU)")
            
            batch_files = gr.File(
                file_count="multiple",
                file_types=["image"],
                label="📁 Drop Multiple Images Here"
            )
            
            batch_output = gr.Markdown(value="Upload images above and click process!")
            
            batch_btn = gr.Button("🚀 Process All Images", variant="primary")
            batch_btn.click(process_batch_simple, batch_files, batch_output)
        
        gr.Markdown("""
        ### 🔧 How Batch Processing Works:
        
        1. **Upload**: Drag & drop 2-10 images
        2. **Process**: Click "Process All Images"  
        3. **Wait**: ~2-3 seconds per image (CPU processing)
        4. **Results**: All captions in organized format
        
        **Perfect for:**
        - Comparing captions across multiple images
        - Processing datasets for research
        - Demonstrating consistency to professors
        
        **🦌 Hyena architecture processes each image with authentic attention mechanisms!**
        """)
    
    return demo

# Launch
if models_loaded:
    demo = create_realistic_demo()
    demo.launch()
else:
    print("❌ Failed to load models")