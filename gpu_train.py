import torch
import argparse
from transformers import BertTokenizerFast
from models.captioner import VisionEncoderViT, HyenaCaptioner
from data.coco_dataset import CocoCaptionDataset
from torch.utils.data import DataLoader
from torchvision import transforms
import os
import time

def gpu_train(args):
    # Force GPU usage
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"🚀 Training on: {device}")
    if torch.cuda.is_available():
        print(f"GPU: {torch.cuda.get_device_name(0)}")
        print(f"GPU Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
    
    tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
    vocab_size = tokenizer.vocab_size

    # Create model with GPU optimization
    encoder = VisionEncoderViT(pretrained=True, proj_dim=args.d_model)
    decoder = HyenaCaptioner(vocab_size=vocab_size, d_model=args.d_model, n_layers=3, hyena_kernel=9)
    
    class ModelWrapper(torch.nn.Module):
        def __init__(self, encoder, decoder):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder
        def forward(self, images, input_ids):
            img_feats = self.encoder(images)
            return self.decoder(img_feats, input_ids)
        def generate(self, img_feats, tokenizer, max_len=20, device='cuda'):
            return self.decoder.generate(img_feats, tokenizer, max_len=max_len, device=device)

    model = ModelWrapper(encoder, decoder).to(device)
    
    # Don't freeze encoder on GPU - we have enough memory
    print("✅ Training full model (encoder + decoder) on GPU")

    # GPU-optimized dataset and loader
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = CocoCaptionDataset(args.img_root, args.train_ann, tokenizer, 
                                     transform=transform, subset=args.subset, max_len=20)
    # GPU can handle larger batches and more workers
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                            num_workers=4, pin_memory=True, persistent_workers=True)

    # GPU-optimized training
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)
    
    # Learning rate scheduler
    scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=3, gamma=0.5)

    print(f"📊 Training dataset size: {len(train_dataset)} samples")
    print(f"🔧 Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad):,}")
    print(f"🏃 Batch size: {args.batch_size}, Workers: 4")
    
    model.train()
    start_time = time.time()
    global_step = 0
    best_loss = float('inf')
    
    for epoch in range(args.epochs):
        epoch_start = time.time()
        epoch_loss = 0
        num_batches = 0
        
        for batch_idx, (imgs, input_ids, _) in enumerate(train_loader):
            imgs = imgs.to(device, non_blocking=True)
            input_ids = input_ids.to(device, non_blocking=True)
            
            # Teacher forcing
            decoder_input = input_ids[:, :-1]
            target = input_ids[:, 1:]
            
            optimizer.zero_grad()
            
            # Forward pass
            logits = model(imgs, decoder_input)
            
            # Reshape for loss computation
            logits_flat = logits.contiguous().view(-1, logits.size(-1))
            target_flat = target.contiguous().view(-1)
            
            loss = criterion(logits_flat, target_flat)
            loss.backward()
            
            # Gradient clipping
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            
            epoch_loss += loss.item()
            num_batches += 1
            global_step += 1
            
            if global_step % 10 == 0:
                elapsed = time.time() - start_time
                print(f"📈 Epoch {epoch}, Step {global_step}, Loss: {loss.item():.4f}, Time: {elapsed:.1f}s")
            
            # Test generation every 50 steps
            if global_step % 50 == 0:
                model.eval()
                with torch.no_grad():
                    img_feats = model.encoder(imgs[:1])
                    generated_ids = model.generate(img_feats, tokenizer, max_len=15, device=device)
                    caption = tokenizer.decode(generated_ids[0].cpu().numpy(), skip_special_tokens=True)
                    print(f"🎯 Sample: '{caption}'")
                model.train()
                
        avg_loss = epoch_loss / max(num_batches, 1)
        epoch_time = time.time() - epoch_start
        print(f"✅ Epoch {epoch} complete! Loss: {avg_loss:.4f}, Time: {epoch_time:.1f}s")
        
        # Step scheduler
        scheduler.step()
        
        # Save best model
        if avg_loss < best_loss:
            best_loss = avg_loss
            os.makedirs('runs', exist_ok=True)
            torch.save({
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'epoch': epoch,
                'loss': avg_loss,
                'args': args
            }, 'runs/gpu_best_model.pth')
            print(f"💾 Saved best model! Loss: {avg_loss:.4f}")
    
    total_time = time.time() - start_time
    print(f"🎉 Training completed! Total time: {total_time:.1f}s")
    
    # Final test generation
    model.eval()
    print("\n🎨 Final Test Generations:")
    with torch.no_grad():
        for i, (imgs, _, _) in enumerate(train_loader):
            if i >= 3:  # Test 3 samples
                break
            imgs = imgs.to(device)
            img_feats = model.encoder(imgs[:1])
            generated_ids = model.generate(img_feats, tokenizer, max_len=20, device=device)
            caption = tokenizer.decode(generated_ids[0].cpu().numpy(), skip_special_tokens=True)
            print(f"  Sample {i+1}: '{caption}'")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_root', required=True)
    parser.add_argument('--train_ann', required=True)
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch_size', type=int, default=16)  # Larger batch for GPU
    parser.add_argument('--lr', type=float, default=0.0001)
    parser.add_argument('--subset', type=int, default=1000)  # More data for GPU
    parser.add_argument('--d_model', type=int, default=512)
    args = parser.parse_args()
    gpu_train(args)