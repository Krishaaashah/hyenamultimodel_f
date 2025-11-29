"""
Minimal GPU training for image captioning - bypassing all complex imports
"""
import os
import sys
import warnings
warnings.filterwarnings('ignore')

# Add current directory to path
sys.path.append('.')

try:
    import torch
    print("✅ PyTorch imported successfully")
    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name()}")
        device = torch.device('cuda')
    else:
        print("Using CPU")
        device = torch.device('cpu')
        
except Exception as e:
    print(f"❌ Error importing PyTorch: {e}")
    sys.exit(1)

try:
    import torch.nn as nn
    from torch.utils.data import DataLoader, Dataset
    import json
    from PIL import Image
    import torchvision.transforms as transforms
    from transformers import BertTokenizer
    print("✅ All basic imports successful")
except Exception as e:
    print(f"❌ Error with imports: {e}")
    sys.exit(1)

# Simple image-text dataset
class SimpleDataset(Dataset):
    def __init__(self, img_dir, ann_file, transform=None, max_samples=100):
        with open(ann_file, 'r') as f:
            data = json.load(f)
        
        self.images = data['images'][:max_samples]
        self.annotations = [ann for ann in data['annotations'] 
                          if ann['image_id'] in [img['id'] for img in self.images]][:max_samples]
        self.img_dir = img_dir
        self.transform = transform or transforms.Compose([
            transforms.Resize((224, 224)),
            transforms.ToTensor(),
            transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
        ])
        
        # Create tokenizer
        self.tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
        
    def __len__(self):
        return len(self.annotations)
    
    def __getitem__(self, idx):
        ann = self.annotations[idx]
        
        # Find corresponding image
        img_info = next(img for img in self.images if img['id'] == ann['image_id'])
        img_path = os.path.join(self.img_dir, img_info['file_name'])
        
        # Load image
        try:
            image = Image.open(img_path).convert('RGB')
            image = self.transform(image)
        except:
            # Fallback to dummy image
            image = torch.zeros(3, 224, 224)
        
        # Tokenize caption
        caption = ann['caption']
        tokens = self.tokenizer(caption, 
                               max_length=32, 
                               padding='max_length', 
                               truncation=True, 
                               return_tensors='pt')
        
        return {
            'image': image,
            'input_ids': tokens['input_ids'].squeeze(),
            'caption': caption
        }

# Simple model
class SimpleCaptioner(nn.Module):
    def __init__(self, vocab_size=30522):
        super().__init__()
        
        # Simple image encoder
        self.image_encoder = nn.Sequential(
            nn.Conv2d(3, 64, 7, 2, 3),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, 3, 1, 1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(128, 512)
        )
        
        # Text embedding
        self.text_embed = nn.Embedding(vocab_size, 512)
        
        # Simple transformer decoder
        self.decoder = nn.TransformerDecoder(
            nn.TransformerDecoderLayer(d_model=512, nhead=8, batch_first=True),
            num_layers=2
        )
        
        # Output projection
        self.output_proj = nn.Linear(512, vocab_size)
        
    def forward(self, images, input_ids):
        # Encode image
        img_features = self.image_encoder(images)  # [batch, 512]
        img_features = img_features.unsqueeze(1)   # [batch, 1, 512]
        
        # Embed text
        text_embeds = self.text_embed(input_ids)   # [batch, seq_len, 512]
        
        # Decode with image as memory
        output = self.decoder(text_embeds, img_features)
        
        # Project to vocabulary
        logits = self.output_proj(output)
        
        return logits

def main():
    print("🚀 Starting minimal GPU training...")
    
    # Create dataset
    print("📊 Creating dataset...")
    try:
        dataset = SimpleDataset(
            img_dir="data/coco/train2017",
            ann_file="data/coco/annotations/captions_train2017.filtered.json",
            max_samples=50  # Very small for quick training
        )
        print(f"Dataset size: {len(dataset)}")
    except Exception as e:
        print(f"❌ Dataset error: {e}")
        return
    
    # Create dataloader
    dataloader = DataLoader(dataset, batch_size=4, shuffle=True, num_workers=0)
    
    # Create model
    print("🔧 Creating model...")
    model = SimpleCaptioner().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=0)  # Ignore padding
    
    # Training
    print("🔥 Training...")
    model.train()
    
    total_loss = 0
    step = 0
    
    for epoch in range(2):
        print(f"\nEpoch {epoch + 1}/2")
        
        for batch_idx, batch in enumerate(dataloader):
            try:
                images = batch['image'].to(device)
                input_ids = batch['input_ids'].to(device)
                
                # Teacher forcing
                targets = input_ids[:, 1:]  # Shift targets
                inputs = input_ids[:, :-1]  # Remove last token
                
                # Forward
                logits = model(images, inputs)
                
                # Loss
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    targets.reshape(-1)
                )
                
                # Backward
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
                
                total_loss += loss.item()
                step += 1
                
                if step % 5 == 0:
                    avg_loss = total_loss / step
                    print(f"  Step {step}: Loss = {loss.item():.4f} (avg: {avg_loss:.4f})")
                
            except Exception as e:
                print(f"⚠️ Batch error: {e}")
                continue
    
    # Save model
    torch.save(model.state_dict(), 'minimal_model.pth')
    print(f"✅ Training complete! Model saved.")
    print(f"📊 Final average loss: {total_loss / step:.4f}")
    
    # Quick test
    print("\n🧪 Testing generation...")
    model.eval()
    
    with torch.no_grad():
        # Test with first batch
        test_batch = next(iter(dataloader))
        test_images = test_batch['image'][:1].to(device)
        
        # Simple greedy generation
        tokenizer = dataset.tokenizer
        generated = [tokenizer.cls_token_id]
        
        for _ in range(15):
            input_tensor = torch.tensor([generated]).to(device)
            logits = model(test_images, input_tensor)
            next_token = torch.argmax(logits[0, -1, :]).item()
            
            if next_token == tokenizer.sep_token_id:
                break
            generated.append(next_token)
        
        caption = tokenizer.decode(generated, skip_special_tokens=True)
        print(f"🎯 Generated caption: '{caption}'")
        print(f"📝 Original: '{test_batch['caption'][0]}'")

if __name__ == "__main__":
    main()