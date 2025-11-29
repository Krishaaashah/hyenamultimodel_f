"""
Simple GPU training script without multiprocessing issues
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from transformers import BertTokenizer
import json
from tqdm import tqdm
import time

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"🚀 Training on: {device}")
if torch.cuda.is_available():
    print(f"GPU: {torch.cuda.get_device_name()}")
    print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1024**3:.1f} GB")

# Import our models
from data.coco_dataset import CocoCaptionDataset
from models.captioner import VisionEncoderViT, HyenaCaptioner

class SimpleCaptionerWrapper(nn.Module):
    def __init__(self):
        super().__init__()
        self.vision_encoder = VisionEncoderViT()
        self.captioner = HyenaCaptioner(
            vocab_size=30522,
            d_model=768,
            num_layers=3,
            kernel_size=9,
            max_seq_len=50
        )
        
    def forward(self, images, input_ids, attention_mask=None):
        image_features = self.vision_encoder(images)
        batch_size, seq_len = input_ids.shape
        
        # Prepare inputs for captioner
        inputs_embeds = self.captioner.embeddings(input_ids)
        
        # Add image features as first token
        combined_embeds = torch.cat([
            image_features.unsqueeze(1),  # Add sequence dimension
            inputs_embeds
        ], dim=1)
        
        # Forward through captioner
        outputs = self.captioner.hyena_layers(combined_embeds)
        logits = self.captioner.output_projection(outputs)
        
        # Return logits for caption tokens (excluding image token)
        return logits[:, 1:, :]  # Remove first token (image)

def train_simple():
    # Load tokenizer
    tokenizer = BertTokenizer.from_pretrained('bert-base-uncased')
    
    # Create dataset with subset
    print("📊 Loading dataset...")
    dataset = CocoCaptionDataset(
        img_root="data/coco/train2017",
        ann_file="data/coco/annotations/captions_train2017.filtered.json",
        tokenizer=tokenizer,
        max_length=50,
        subset_size=500  # Smaller subset for reliable training
    )
    
    # Create dataloader with single worker to avoid multiprocessing
    dataloader = DataLoader(dataset, batch_size=16, shuffle=True, num_workers=0)
    
    # Create model
    print("🔧 Creating model...")
    model = SimpleCaptionerWrapper().to(device)
    
    # Optimizer and loss
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4)
    criterion = nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    
    # Training loop
    print("🔥 Starting training...")
    model.train()
    
    total_loss = 0
    step = 0
    
    for epoch in range(3):
        print(f"\n📈 Epoch {epoch + 1}/3")
        epoch_loss = 0
        
        for batch_idx, batch in enumerate(tqdm(dataloader, desc=f"Epoch {epoch + 1}")):
            try:
                images = batch['image'].to(device)
                input_ids = batch['input_ids'].to(device)
                
                # Teacher forcing: use caption as input and target
                target_ids = input_ids[:, 1:]  # Shift for next token prediction
                input_ids = input_ids[:, :-1]   # Remove last token from input
                
                # Forward pass
                logits = model(images, input_ids)
                
                # Calculate loss
                loss = criterion(
                    logits.reshape(-1, logits.size(-1)),
                    target_ids.reshape(-1)
                )
                
                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                
                total_loss += loss.item()
                epoch_loss += loss.item()
                step += 1
                
                # Print progress every 10 steps
                if step % 10 == 0:
                    avg_loss = total_loss / step
                    print(f"  Step {step}: Loss = {loss.item():.4f}, Avg = {avg_loss:.4f}")
                
                # Save checkpoint every 50 steps
                if step % 50 == 0:
                    torch.save({
                        'model_state_dict': model.state_dict(),
                        'optimizer_state_dict': optimizer.state_dict(),
                        'step': step,
                        'loss': loss.item(),
                    }, f'checkpoint_step_{step}.pth')
                    print(f"💾 Saved checkpoint at step {step}")
                
            except Exception as e:
                print(f"⚠️ Error in batch {batch_idx}: {e}")
                continue
        
        avg_epoch_loss = epoch_loss / len(dataloader)
        print(f"📊 Epoch {epoch + 1} completed: Avg Loss = {avg_epoch_loss:.4f}")
    
    # Save final model
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'final_step': step,
        'tokenizer': tokenizer,
    }, 'simple_gpu_model_final.pth')
    
    print(f"🎉 Training completed! Final model saved.")
    print(f"📈 Total steps: {step}")
    print(f"📊 Final average loss: {total_loss / step:.4f}")
    
    return model, tokenizer

def test_generation(model, tokenizer, test_images=3):
    """Test the trained model with a few images"""
    print(f"\n🧪 Testing caption generation...")
    
    # Load a few test images
    import os
    from PIL import Image
    from torchvision import transforms
    
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    # Get some test images
    test_dir = "data/coco/val2017"
    test_files = [f for f in os.listdir(test_dir) if f.endswith('.jpg')][:test_images]
    
    model.eval()
    with torch.no_grad():
        for i, filename in enumerate(test_files):
            print(f"\n🖼️ Testing image {i+1}: {filename}")
            
            # Load and preprocess image
            img_path = os.path.join(test_dir, filename)
            image = Image.open(img_path).convert('RGB')
            image_tensor = transform(image).unsqueeze(0).to(device)
            
            # Generate caption
            caption = generate_caption(model, tokenizer, image_tensor)
            print(f"📝 Generated: {caption}")

def generate_caption(model, tokenizer, image_tensor, max_length=50):
    """Generate caption for a single image"""
    model.eval()
    
    with torch.no_grad():
        # Start with [CLS] token
        generated_ids = [tokenizer.cls_token_id]
        
        for _ in range(max_length - 1):
            # Prepare input
            input_ids = torch.tensor([generated_ids]).to(device)
            
            # Get logits
            logits = model(image_tensor, input_ids)
            
            # Get next token (greedy decoding)
            next_token_logits = logits[0, -1, :]
            next_token_id = torch.argmax(next_token_logits).item()
            
            # Check for end tokens
            if next_token_id in [tokenizer.sep_token_id, tokenizer.pad_token_id]:
                break
            
            generated_ids.append(next_token_id)
        
        # Decode caption
        caption = tokenizer.decode(generated_ids, skip_special_tokens=True)
        return caption

if __name__ == "__main__":
    print("🚀 Starting Simple GPU Training!")
    
    # Train the model
    model, tokenizer = train_simple()
    
    # Test generation
    test_generation(model, tokenizer)
    
    print("\n✅ All done! Check the generated captions above.")