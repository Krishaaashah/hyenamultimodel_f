#!/usr/bin/env python3
"""
📊 BLEU Score Evaluation for Hyena Image Captioning
Comprehensive evaluation with BLEU-1, BLEU-2, BLEU-4 metrics
"""

import torch
import json
import sys
import os
from tqdm import tqdm
from transformers import GPT2TokenizerFast
from nltk.translate.bleu_score import sentence_bleu, corpus_bleu
from nltk.tokenize import word_tokenize
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from models.captioner import HyenaCaptioner, VisionEncoderViT
from data.coco_dataset import CocoCaptionDataset

class BLEUEvaluator:
    def __init__(self, model_path='best_caption_model.pt'):
        print("📊 BLEU Score Evaluation for Hyena Image Captioning")
        print("=" * 60)
        
        # Device setup
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Device: {self.device}")
        
        # Load tokenizer
        self.tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        self.tokenizer.pad_token = self.tokenizer.eos_token
        
        # Load trained model
        self.load_model(model_path)
        
    def load_model(self, model_path):
        """Load the trained model"""
        if not os.path.exists(model_path):
            print(f"❌ Model file not found: {model_path}")
            print("Available models:")
            for f in os.listdir('.'):
                if f.endswith('.pt'):
                    print(f"  - {f}")
            return False
        
        print(f"📂 Loading model from: {model_path}")
        checkpoint = torch.load(model_path, map_location=self.device)
        
        # Initialize models
        self.vision_encoder = VisionEncoderViT(pretrained=True, proj_dim=512)
        self.model = HyenaCaptioner(
            vocab_size=len(self.tokenizer),
            d_model=512,
            n_layers=4,
            hyena_kernel=9,
            pad_token_id=self.tokenizer.pad_token_id
        )
        
        # Load state dicts
        self.vision_encoder.load_state_dict(checkpoint['vision_encoder_state_dict'])
        self.model.load_state_dict(checkpoint['model_state_dict'])
        
        # Move to device and set to eval mode
        self.vision_encoder.to(self.device)
        self.model.to(self.device)
        self.vision_encoder.eval()
        self.model.eval()
        
        print(f"✅ Model loaded successfully")
        print(f"Training step: {checkpoint.get('step', 'unknown')}")
        print(f"Training loss: {checkpoint.get('loss', 'unknown'):.4f}")
        
        return True
    
    def generate_caption(self, image_tensor):
        """Generate caption for a single image"""
        try:
            with torch.no_grad():
                # Extract vision features
                img_feats = self.vision_encoder(image_tensor.unsqueeze(0))
                
                # Generate caption
                caption = self.model.generate(
                    img_feats,
                    tokenizer=self.tokenizer,
                    max_len=30,
                    device=self.device,
                    temperature=0.7
                )
                
                return caption[0] if isinstance(caption, list) else caption
        except Exception as e:
            print(f"Error generating caption: {e}")
            return "error generating caption"
    
    def evaluate_bleu_scores(self, num_samples=1000):
        """Evaluate BLEU scores on validation set"""
        print(f"\n🎯 Evaluating BLEU Scores on {num_samples} samples...")
        
        # Load validation dataset
        val_dataset = CocoCaptionDataset(
            img_root='data/coco/val2017',
            ann_file='data/coco/annotations/captions_val2017.json',
            tokenizer=self.tokenizer,
            max_len=77
        )
        
        # Select subset for evaluation
        if len(val_dataset) > num_samples:
            import random
            random.seed(42)
            indices = random.sample(range(len(val_dataset)), num_samples)
            val_subset = torch.utils.data.Subset(val_dataset, indices)
        else:
            val_subset = val_dataset
        
        print(f"Evaluating on {len(val_subset)} samples...")
        
        # Collect predictions and references
        all_predictions = []
        all_references = []
        
        # Individual BLEU scores for analysis
        bleu1_scores = []
        bleu2_scores = []
        bleu4_scores = []
        
        progress_bar = tqdm(val_subset, desc="Generating captions")
        
        for i, (image, input_ids, _) in enumerate(progress_bar):
            try:
                # Generate prediction
                image = image.to(self.device)
                predicted_caption = self.generate_caption(image)
                
                # Get reference caption
                tokens = input_ids[input_ids != self.tokenizer.pad_token_id]
                reference_caption = self.tokenizer.decode(tokens, skip_special_tokens=True)
                
                # Tokenize for BLEU calculation
                pred_tokens = word_tokenize(predicted_caption.lower())
                ref_tokens = word_tokenize(reference_caption.lower())
                
                # Calculate individual BLEU scores
                try:
                    bleu1 = sentence_bleu([ref_tokens], pred_tokens, weights=(1, 0, 0, 0))
                    bleu2 = sentence_bleu([ref_tokens], pred_tokens, weights=(0.5, 0.5, 0, 0))
                    bleu4 = sentence_bleu([ref_tokens], pred_tokens, weights=(0.25, 0.25, 0.25, 0.25))
                    
                    bleu1_scores.append(bleu1)
                    bleu2_scores.append(bleu2)
                    bleu4_scores.append(bleu4)
                except:
                    # Skip if BLEU calculation fails
                    continue
                
                # Store for corpus BLEU
                all_predictions.append(pred_tokens)
                all_references.append([ref_tokens])  # List of lists for corpus_bleu
                
                # Show progress
                if len(bleu4_scores) > 0:
                    avg_bleu4 = sum(bleu4_scores) / len(bleu4_scores)
                    progress_bar.set_postfix({'BLEU-4': f'{avg_bleu4*100:.1f}'})
                
                # Show some examples
                if i < 5:
                    print(f"\nExample {i+1}:")
                    print(f"  Reference: {reference_caption}")
                    print(f"  Generated: {predicted_caption}")
                    if len(bleu4_scores) > 0:
                        print(f"  BLEU-4: {bleu4_scores[-1]*100:.1f}")
                
            except Exception as e:
                print(f"Error processing sample {i}: {e}")
                continue
        
        # Calculate final scores
        if len(all_predictions) == 0:
            print("❌ No valid predictions generated")
            return None
        
        print(f"\n📊 BLEU Score Results ({len(all_predictions)} valid samples):")
        print("=" * 50)
        
        # Sentence-level BLEU (average)
        avg_bleu1 = sum(bleu1_scores) / len(bleu1_scores) if bleu1_scores else 0
        avg_bleu2 = sum(bleu2_scores) / len(bleu2_scores) if bleu2_scores else 0
        avg_bleu4 = sum(bleu4_scores) / len(bleu4_scores) if bleu4_scores else 0
        
        print(f"Sentence-level BLEU (averaged):")
        print(f"  BLEU-1: {avg_bleu1*100:.2f}")
        print(f"  BLEU-2: {avg_bleu2*100:.2f}")
        print(f"  BLEU-4: {avg_bleu4*100:.2f}")
        
        # Corpus-level BLEU
        try:
            corpus_bleu1 = corpus_bleu(all_references, all_predictions, weights=(1, 0, 0, 0))
            corpus_bleu2 = corpus_bleu(all_references, all_predictions, weights=(0.5, 0.5, 0, 0))
            corpus_bleu4 = corpus_bleu(all_references, all_predictions, weights=(0.25, 0.25, 0.25, 0.25))
            
            print(f"\nCorpus-level BLEU:")
            print(f"  BLEU-1: {corpus_bleu1*100:.2f}")
            print(f"  BLEU-2: {corpus_bleu2*100:.2f}")
            print(f"  BLEU-4: {corpus_bleu4*100:.2f}")
        except:
            print("Could not calculate corpus BLEU")
        
        # Performance assessment
        print(f"\n🎯 Performance Assessment:")
        if avg_bleu4 >= 0.35:
            print("🏆 EXCELLENT! State-of-the-art performance")
        elif avg_bleu4 >= 0.25:
            print("🥇 VERY GOOD! Strong captioning performance")
        elif avg_bleu4 >= 0.15:
            print("🥈 GOOD! Decent captioning ability")
        elif avg_bleu4 >= 0.10:
            print("🥉 FAIR! Basic captioning capability")
        else:
            print("⚠️  NEEDS IMPROVEMENT! Consider more training")
        
        return {
            'bleu1': avg_bleu1,
            'bleu2': avg_bleu2,
            'bleu4': avg_bleu4,
            'corpus_bleu1': corpus_bleu1 if 'corpus_bleu1' in locals() else None,
            'corpus_bleu2': corpus_bleu2 if 'corpus_bleu2' in locals() else None,
            'corpus_bleu4': corpus_bleu4 if 'corpus_bleu4' in locals() else None,
            'num_samples': len(all_predictions)
        }

if __name__ == "__main__":
    # Look for available model files
    model_files = [f for f in os.listdir('.') if f.endswith('.pt')]
    
    if not model_files:
        print("❌ No trained model files found!")
        print("Please run training first to generate a model file.")
        sys.exit(1)
    
    # Use the best model if available, otherwise use any available model
    if 'best_caption_model.pt' in model_files:
        model_path = 'best_caption_model.pt'
    elif 'final_caption_model.pt' in model_files:
        model_path = 'final_caption_model.pt'
    else:
        model_path = model_files[0]
    
    print(f"Using model: {model_path}")
    
    try:
        evaluator = BLEUEvaluator(model_path)
        if evaluator.load_model(model_path):
            scores = evaluator.evaluate_bleu_scores(num_samples=500)  # Evaluate on 500 samples
            print(f"\n🎉 Evaluation completed!")
        else:
            print("❌ Failed to load model")
    except Exception as e:
        print(f"❌ Evaluation failed: {e}")
        import traceback
        traceback.print_exc()