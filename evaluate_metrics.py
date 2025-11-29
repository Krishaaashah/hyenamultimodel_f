import argparse
import torch
import json
from transformers import BertTokenizerFast
from models.captioner import VisionEncoderViT, HyenaCaptioner
from utils import load_checkpoint
from PIL import Image
from torchvision import transforms
from data.coco_dataset import CocoCaptionDataset
from torch.utils.data import DataLoader
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
import nltk
nltk.download('punkt', quiet=True)

def evaluate_model(args):
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
    
    # Load model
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
    
    # Load validation dataset
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    ])
    
    val_dataset = CocoCaptionDataset(args.img_root, args.ann_file, tokenizer, transform=transform, subset=args.subset)
    val_loader = DataLoader(val_dataset, batch_size=1, shuffle=False, num_workers=0)
    
    model.eval()
    bleu_scores = []
    rouge_scores = []
    rouge_scorer_obj = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
    smoother = SmoothingFunction()
    
    print(f"Evaluating on {len(val_dataset)} samples...")
    
    for i, (imgs, _, captions) in enumerate(val_loader):
        if i >= args.max_samples:
            break
            
        imgs = imgs.to(device)
        img_feats = model.encoder(imgs)
        
        # Generate caption
        generated_ids = model.generate(img_feats, tokenizer, max_len=30, device=device)
        generated_caption = tokenizer.decode(generated_ids[0].cpu().numpy(), skip_special_tokens=True)
        
        # Get reference caption
        reference_caption = captions[0] if isinstance(captions[0], str) else captions[0][0]
        
        print(f"\nSample {i+1}:")
        print(f"Generated: {generated_caption}")
        print(f"Reference: {reference_caption}")
        
        # Calculate BLEU score
        reference_tokens = reference_caption.lower().split()
        generated_tokens = generated_caption.lower().split()
        
        if len(generated_tokens) > 0:
            bleu = sentence_bleu([reference_tokens], generated_tokens, smoothing_function=smoother.method1)
            bleu_scores.append(bleu)
            
            # Calculate ROUGE scores
            rouge_scores_sample = rouge_scorer_obj.score(reference_caption, generated_caption)
            rouge_scores.append(rouge_scores_sample)
        
        if i % 10 == 0:
            print(f"Processed {i+1} samples...")
    
    # Calculate average scores
    if bleu_scores:
        avg_bleu = np.mean(bleu_scores)
        avg_rouge1 = np.mean([score['rouge1'].fmeasure for score in rouge_scores])
        avg_rouge2 = np.mean([score['rouge2'].fmeasure for score in rouge_scores])
        avg_rougeL = np.mean([score['rougeL'].fmeasure for score in rouge_scores])
        
        print(f"\n=== EVALUATION RESULTS ===")
        print(f"Average BLEU Score: {avg_bleu:.4f}")
        print(f"Average ROUGE-1: {avg_rouge1:.4f}")
        print(f"Average ROUGE-2: {avg_rouge2:.4f}")
        print(f"Average ROUGE-L: {avg_rougeL:.4f}")
        print(f"Samples evaluated: {len(bleu_scores)}")
    else:
        print("No valid generations to evaluate!")

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--img_root', required=True)
    parser.add_argument('--ann_file', required=True)
    parser.add_argument('--checkpoint', default=None)
    parser.add_argument('--d_model', type=int, default=512)
    parser.add_argument('--subset', type=int, default=50)
    parser.add_argument('--max_samples', type=int, default=20)
    args = parser.parse_args()
    evaluate_model(args)