import argparse
import torch
from torch.utils.data import DataLoader
from transformers import BertTokenizerFast
from models.captioner import VisionEncoderViT, HyenaCaptioner
from data.coco_dataset import CocoCaptionDataset
from utils import save_checkpoint


def train(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
    # small vocab: use tokenizer vocab size
    vocab_size = tokenizer.vocab_size

    encoder = VisionEncoderViT(pretrained=True, proj_dim=args.d_model)
    decoder = HyenaCaptioner(vocab_size=vocab_size, d_model=args.d_model, n_layers=args.layers, hyena_kernel=args.hyena_kernel, pad_token_id=tokenizer.pad_token_id)
    # create a composite model container for convenience
    class ModelWrapper(torch.nn.Module):
        def __init__(self, encoder, decoder):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder
        def forward(self, images, input_ids):
            img_feats = self.encoder(images)
            return self.decoder(img_feats, input_ids)
        def generate(self, img_feats, tokenizer, max_len=30, device='cuda'):
            return self.decoder.generate(img_feats, tokenizer, max_len=max_len, device=device)

    model = ModelWrapper(encoder, decoder).to(device)
    # If running on CPU, freeze the encoder to avoid expensive backward through a large backbone
    if device == 'cpu':
        for p in encoder.parameters():
            p.requires_grad = False

    # ViT expects ImageNet-normalized images
    from torchvision import transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    train_dataset = CocoCaptionDataset(args.img_root, args.train_ann, tokenizer, transform=transform, subset=args.subset)
    train_loader = DataLoader(train_dataset, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers, pin_memory=True)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-2)
    criterion = torch.nn.CrossEntropyLoss(ignore_index=tokenizer.pad_token_id)

    model.train()
    global_step = 0
    print(f"Training dataset size: {len(train_dataset)} samples, batch_size={args.batch_size}")
    for epoch in range(args.epochs):
        for imgs, input_ids, _ in train_loader:
            imgs = imgs.to(device)
            input_ids = input_ids.to(device)
            # teacher forcing: predict tokens shifted left
            decoder_input = input_ids[:, :-1]
            target = input_ids[:, 1:]
            logits = model(imgs, decoder_input)
            # logits is now (B, L, vocab_size), target is (B, L)
            # Reshape for cross entropy: (B*L, vocab_size) and (B*L,)
            logits = logits.contiguous().view(-1, logits.size(-1))
            target = target.contiguous().view(-1)
            loss = criterion(logits, target)
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()

            global_step += 1
            if global_step % 10 == 0:
                print(f"Step {global_step} | epoch {epoch} | loss {loss.item():.4f}")
            if global_step % args.save_every == 0:
                checkpoint_state = {
                    'model_state': model.state_dict(),
                    'optimizer_state': optimizer.state_dict(),
                    'epoch': epoch,
                    'global_step': global_step
                }
                save_checkpoint(checkpoint_state, f'runs/checkpoint_{global_step}.pth')
                print(f"Saved checkpoint at step {global_step}")
        print(f"Epoch {epoch} finished")
    
    # Save final checkpoint
    final_state = {
        'model_state': model.state_dict(),
        'optimizer_state': optimizer.state_dict(),
        'epoch': epoch,
        'global_step': global_step
    }
    save_checkpoint(final_state, 'runs/final.pth')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_root', required=True)
    parser.add_argument('--train_ann', '--ann', dest='train_ann', required=True, help='Path to COCO captions json (alias --ann supported)')
    parser.add_argument('--epochs', type=int, default=3)
    parser.add_argument('--batch_size', type=int, default=32)
    parser.add_argument('--lr', type=float, default=5e-5)
    parser.add_argument('--subset', type=int, default=None)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--layers', type=int, default=3)
    parser.add_argument('--hyena_kernel', type=int, default=9)
    parser.add_argument('--save_every', type=int, default=1000)
    parser.add_argument('--num_workers', type=int, default=0, help='number of DataLoader workers (0 for Windows)')
    args = parser.parse_args()
    train(args)
