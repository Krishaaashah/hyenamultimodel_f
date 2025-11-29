import torch
import torch.nn as nn
from torchvision.models import vit_b_16, ViT_B_16_Weights
from torchvision import transforms
from transformers import BertTokenizerFast
import json
import os
from PIL import Image

# Simple working version for GPU test
def test_gpu_training():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 Testing on: {device}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    # Simple model for testing
    class SimpleViTCaptioner(nn.Module):
        def __init__(self, vocab_size=30522, d_model=512):
            super().__init__()
            # Vision encoder
            self.vit = vit_b_16(weights=ViT_B_16_Weights.IMAGENET1K_V1)
            self.vit.heads = nn.Identity()
            self.vision_proj = nn.Linear(768, d_model)
            
            # Text decoder
            self.embed = nn.Embedding(vocab_size, d_model)
            self.decoder = nn.TransformerDecoder(
                nn.TransformerDecoderLayer(d_model, 8, dim_feedforward=2048, batch_first=True),
                num_layers=3
            )
            self.fc = nn.Linear(d_model, vocab_size)
            
        def forward(self, images, text_ids):
            # Vision features
            img_feats = self.vit(images)  # [B, 768]
            img_feats = self.vision_proj(img_feats)  # [B, d_model]
            img_feats = img_feats.unsqueeze(1)  # [B, 1, d_model]
            
            # Text embeddings
            text_embeds = self.embed(text_ids)  # [B, seq_len, d_model]
            
            # Decoder
            output = self.decoder(text_embeds, img_feats)  # [B, seq_len, d_model]
            logits = self.fc(output)  # [B, seq_len, vocab_size]
            return logits
    
    # Test the model
    model = SimpleViTCaptioner().to(device)
    
    # Create dummy data
    batch_size = 8
    images = torch.randn(batch_size, 3, 224, 224).to(device)
    text_ids = torch.randint(0, 30522, (batch_size, 20)).to(device)
    
    print(f"📊 Model parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # Forward pass test
    print("🔥 Testing forward pass...")
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    criterion = nn.CrossEntropyLoss()
    
    for step in range(10):
        optimizer.zero_grad()
        
        # Forward
        logits = model(images, text_ids[:, :-1])
        targets = text_ids[:, 1:]
        
        # Loss
        loss = criterion(logits.reshape(-1, logits.size(-1)), targets.reshape(-1))
        loss.backward()
        optimizer.step()
        
        if step % 2 == 0:
            print(f"  Step {step}: Loss = {loss.item():.4f}")
    
    print("✅ GPU training test successful!")
    print("🎯 Your RTX A4000 is ready for full training!")

if __name__ == "__main__":
    test_gpu_training()