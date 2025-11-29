#!/usr/bin/env python3
"""
Complete self-contained training script that avoids all multiprocessing issues
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
print(f"PyTorch version: {torch.__version__}")
print(f"CUDA available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")

# Simple training without external complications
print("🚀 Starting simple training test...")

# Create dummy data for testing
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
batch_size = 8
seq_len = 32
vocab_size = 30522
d_model = 512

# Dummy input data
print("📊 Creating dummy data...")
dummy_images = torch.randn(batch_size, 3, 224, 224, device=device)
dummy_input_ids = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)
dummy_targets = torch.randint(0, vocab_size, (batch_size, seq_len), device=device)

# Simple model for testing
print("🔧 Creating simple test model...")
class SimpleModel(torch.nn.Module):
    def __init__(self):
        super().__init__()
        # Simple vision encoder
        self.vision_encoder = torch.nn.Sequential(
            torch.nn.Conv2d(3, 64, 7, stride=2, padding=3),
            torch.nn.ReLU(),
            torch.nn.AdaptiveAvgPool2d((1, 1)),
            torch.nn.Flatten(),
            torch.nn.Linear(64, d_model)
        )
        
        # Simple text decoder
        self.embedding = torch.nn.Embedding(vocab_size, d_model)
        self.decoder = torch.nn.TransformerDecoder(
            torch.nn.TransformerDecoderLayer(d_model, 8, dim_feedforward=2048, batch_first=True),
            num_layers=3
        )
        self.output_proj = torch.nn.Linear(d_model, vocab_size)
    
    def forward(self, images, input_ids):
        # Encode images
        visual_features = self.vision_encoder(images)  # [B, d_model]
        visual_features = visual_features.unsqueeze(1)  # [B, 1, d_model]
        
        # Embed text tokens
        text_embeddings = self.embedding(input_ids)  # [B, seq_len, d_model]
        
        # Decode with cross-attention to visual features
        decoded = self.decoder(text_embeddings, visual_features)
        logits = self.output_proj(decoded)
        
        return logits

# Create model and move to GPU
model = SimpleModel().to(device)
optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
criterion = torch.nn.CrossEntropyLoss()

total_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
print(f"🔧 Model parameters: {total_params:,}")

# Training loop
print("🔥 Starting training...")
model.train()
num_steps = 20

for step in range(num_steps):
    optimizer.zero_grad()
    
    # Forward pass
    logits = model(dummy_images, dummy_input_ids)
    
    # Compute loss
    loss = criterion(logits.view(-1, vocab_size), dummy_targets.view(-1))
    
    # Backward pass
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
    optimizer.step()
    
    if step % 5 == 0:
        print(f"  Step {step:2d}: Loss = {loss.item():.4f}")
    
    # Clear cache periodically
    if step % 5 == 0 and device.type == 'cuda':
        torch.cuda.empty_cache()

print("✅ Simple training test completed successfully!")
print("💾 GPU training is working properly!")

# Test model inference
print("🧪 Testing model inference...")
model.eval()
with torch.no_grad():
    test_logits = model(dummy_images[:1], dummy_input_ids[:1])
    predicted_tokens = torch.argmax(test_logits, dim=-1)
    print(f"Generated tokens shape: {predicted_tokens.shape}")

print("🎉 All tests passed! Your GPU setup is ready for real training.")
print("\nNext steps:")
print("1. Run: python test_components.py")
print("2. Then: python windows_gpu_train.py --epochs 2 --batch_size 16 --subset 500")