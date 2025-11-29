import argparse
import torch
from transformers import BertTokenizerFast
from models.captioner import VisionEncoderViT, HyenaCaptioner
from utils import load_checkpoint
from PIL import Image
from torchvision import transforms

# simple eval: load image(s) and generate captions

def run_demo(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
    # instantiate model with tokenizer vocab
    encoder = VisionEncoderViT(pretrained=True, proj_dim=args.d_model)
    decoder = HyenaCaptioner(vocab_size=tokenizer.vocab_size, d_model=args.d_model)
    class Wrapper(torch.nn.Module):
        def __init__(self, encoder, decoder):
            super().__init__()
            self.encoder = encoder
            self.decoder = decoder
        def forward(self, images, input_ids):
            return self.decoder(self.encoder(images), input_ids)
        def generate(self, img_feats, tokenizer, max_len=30, device='cuda'):
            return self.decoder.generate(img_feats, tokenizer, max_len=max_len, device=device)

    model = Wrapper(encoder, decoder).to(device)
    if args.checkpoint:
        load_checkpoint(args.checkpoint, model, map_location=device)
    transform = transforms.Compose([
        transforms.Resize((224,224)), 
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    img = Image.open(args.image).convert('RGB')
    img_t = transform(img).unsqueeze(0).to(device)
    img_feats = model.encoder(img_t)
    ids = model.generate(img_feats, tokenizer, max_len=30, device=device)
    print('Generated tokens:', ids)
    print('Caption:', tokenizer.decode(ids[0].cpu().numpy(), skip_special_tokens=True))

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--image', required=True)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--d_model', type=int, default=512)
    args = parser.parse_args()
    run_demo(args)
