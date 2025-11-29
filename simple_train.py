import torch
import argparse
from transformers import BertTokenizerFast
from models.captioner import VisionEncoderViT, HyenaCaptioner
from data.coco_dataset import CocoCaptionDataset
from torch.utils.data import DataLoader
from torchvision import transforms
import os

def simple_train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    print(f"Training on: {device}")
    
    tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
    vocab_size = tokenizer.vocab_size

    # Create model
    encoder = VisionEncoderViT(pretrained=True, proj_dim=args.d_model)
    decoder = HyenaCaptioner(vocab_size=vocab_size, d_model=args.d_model, n_layers=2, hyena_kernel=7)
    
    class ModelWrapper(torch.nn.Module):
        def __init__(self, encoder, decoder):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder
        def forward(self, images, input_ids):
            img_feats = self.encoder(images)
            return self.decoder(img_feats, input_ids)
        def generate(self, img_feats, tokenizer, max_len=20, device='cpu'):
            return self.decoder.generate(img_feats, tokenizer, max_len=max_len, device=device)

    model = ModelWrapper(encoder, decoder).to(device)
    
    # Freeze encoder for faster training
    for p in encoder.parameters():
        p.requires_grad = False
    print("Frozen encoder weights for faster training")

    # Simple dataset and loader
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    train_dataset = CocoCaptionDataset(args.img_root, args.train_ann, tokenizer, 
                                     transform=transform, subset=args.subset, max_len=15)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, 
                            num_workers=0, pin_memory=False)

    # Simple optimizer with lower learning rate
    optimizer = torch.optim.Adam([p for p in model.parameters() if p.requires_grad], 
                                lr=args.lr, weight_decay=1e-3)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    print(f"Training dataset size: {len(train_dataset)} samples")
    print(f"Trainable parameters: {sum(p.numel() for p in model.parameters() if p.requires_grad)}")
    
    model.train()
    global_step = 0
    best_loss = float('inf')
    
    for epoch in range(args.epochs):
        epoch_loss = 0
        num_batches = 0
        
        for batch_idx, (imgs, input_ids, _) in enumerate(train_loader):
            imgs = imgs.to(device)
            input_ids = input_ids.to(device)
            
            # Teacher forcing
            decoder_input = input_ids[:, :-1]
            target = input_ids[:, 1:]
            
            optimizer.zero_grad()
            
            try:
                logits = model(imgs, decoder_input)
                
                # Reshape for loss computation
                logits_flat = logits.contiguous().view(-1, logits.size(-1))
                target_flat = target.contiguous().view(-1)
                
                loss = criterion(logits_flat, target_flat)
                loss.backward()
                
                # Clip gradients
                torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
                optimizer.step()
                
                epoch_loss += loss.item()
                num_batches += 1
                global_step += 1
                
                if global_step % 5 == 0:
                    print(f"Epoch {epoch}, Step {global_step}, Loss: {loss.item():.4f}")
                
                # Test generation every 20 steps
                if global_step % 20 == 0:
                    model.eval()
                    with torch.no_grad():
                        img_feats = model.encoder(imgs[:1])
                        generated_ids = model.generate(img_feats, tokenizer, max_len=10, device=device)
                        caption = tokenizer.decode(generated_ids[0].cpu().numpy(), skip_special_tokens=True)
                        print(f"Sample generation: '{caption}'")
                    model.train()
                    
            except Exception as e:
                print(f"Error in batch {batch_idx}: {e}")
                continue
                
        avg_loss = epoch_loss / max(num_batches, 1)
        print(f"Epoch {epoch} completed. Average loss: {avg_loss:.4f}")
        
        # Save if loss improved
        if avg_loss < best_loss:
            best_loss = avg_loss
            os.makedirs('runs', exist_ok=True)
            torch.save({
                'model_state': model.state_dict(),
                'optimizer_state': optimizer.state_dict(),
                'epoch': epoch,
                'loss': avg_loss
            }, 'runs/best_model.pth')
            print(f"Saved best model with loss {avg_loss:.4f}")
    
    print("Training completed!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_root', required=True)
    parser.add_argument('--train_ann', required=True)
    parser.add_argument('--epochs', type=int, default=5)
    parser.add_argument('--batch_size', type=int, default=4)
    parser.add_argument('--lr', type=float, default=0.0003)
    parser.add_argument('--subset', type=int, default=100)
    parser.add_argument('--d_model', type=int, default=512)
    args = parser.parse_args()
    simple_train(args)