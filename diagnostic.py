#!/usr/bin/env python3
"""
🔍 DIAGNOSTIC VERSION - Find the exact problem
"""

import torch
import torch.nn as nn
import os
import sys
from transformers import GPT2TokenizerFast
import warnings
warnings.filterwarnings('ignore')

# Add project root to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

def test_imports():
    print("🔍 Testing imports...")
    try:
        from models.captioner import HyenaCaptioner, VisionEncoderViT
        print("✅ Model imports successful")
        return True
    except Exception as e:
        print(f"❌ Model import error: {e}")
        return False

def test_dataset():
    print("🔍 Testing dataset...")
    try:
        from data.coco_dataset import CocoCaptionDataset
        print("✅ Dataset import successful")
        return True
    except Exception as e:
        print(f"❌ Dataset import error: {e}")
        return False

def test_gpu():
    print("🔍 Testing GPU...")
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    if device.type == 'cuda':
        print(f"GPU: {torch.cuda.get_device_name()}")
        print(f"Memory: {torch.cuda.get_device_properties(0).total_memory / 1e9:.1f} GB")
        
        # Test GPU allocation
        try:
            test_tensor = torch.zeros(1000, 1000).cuda()
            print("✅ GPU allocation successful")
            del test_tensor
            torch.cuda.empty_cache()
            return True
        except Exception as e:
            print(f"❌ GPU allocation error: {e}")
            return False
    else:
        print("⚠️ No CUDA available")
        return False

def test_model_creation():
    print("🔍 Testing model creation...")
    try:
        from models.captioner import HyenaCaptioner, VisionEncoderViT
        
        tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        tokenizer.pad_token = tokenizer.eos_token
        
        print("📝 Tokenizer loaded")
        
        # Test ViT encoder
        vit_encoder = VisionEncoderViT(pretrained=True, proj_dim=640)
        print("✅ ViT encoder created")
        
        # Test Hyena decoder
        hyena_decoder = HyenaCaptioner(
            vocab_size=len(tokenizer),
            d_model=640,
            n_layers=6,
            hyena_kernel=9,
            pad_token_id=tokenizer.pad_token_id
        )
        print("✅ Hyena decoder created")
        
        # Test GPU transfer
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        vit_encoder.to(device)
        hyena_decoder.to(device)
        print("✅ Models moved to GPU")
        
        return True
        
    except Exception as e:
        print(f"❌ Model creation error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_dataset_loading():
    print("🔍 Testing dataset loading...")
    try:
        from data.coco_dataset import CocoCaptionDataset
        
        tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        tokenizer.pad_token = tokenizer.eos_token
        
        # Try to load just a few samples
        dataset = CocoCaptionDataset(
            img_root='data/coco/train2017',
            ann_file='data/coco/annotations/captions_train2017.json',
            tokenizer=tokenizer,
            max_len=77
        )
        
        print(f"✅ Dataset loaded: {len(dataset)} samples")
        
        # Test getting one sample
        sample = dataset[0]
        print("✅ Sample retrieval successful")
        
        return True
        
    except Exception as e:
        print(f"❌ Dataset loading error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_dataloader():
    print("🔍 Testing DataLoader...")
    try:
        from data.coco_dataset import CocoCaptionDataset
        from torch.utils.data import DataLoader, Subset
        
        tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        tokenizer.pad_token = tokenizer.eos_token
        
        dataset = CocoCaptionDataset(
            img_root='data/coco/train2017',
            ann_file='data/coco/annotations/captions_train2017.json',
            tokenizer=tokenizer,
            max_len=77
        )
        
        # Create small subset
        subset = Subset(dataset, range(min(32, len(dataset))))
        
        loader = DataLoader(
            subset,
            batch_size=4,
            shuffle=False,
            num_workers=0,
            pin_memory=True,
            drop_last=True
        )
        
        print("✅ DataLoader created")
        
        # Test iteration
        for i, batch in enumerate(loader):
            print(f"✅ Batch {i} loaded: {[x.shape if hasattr(x, 'shape') else type(x) for x in batch]}")
            if i >= 2:  # Test first 3 batches
                break
        
        return True
        
    except Exception as e:
        print(f"❌ DataLoader error: {e}")
        import traceback
        traceback.print_exc()
        return False

def test_forward_pass():
    print("🔍 Testing forward pass...")
    try:
        from models.captioner import HyenaCaptioner, VisionEncoderViT
        from data.coco_dataset import CocoCaptionDataset
        from torch.utils.data import DataLoader, Subset
        
        device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        tokenizer = GPT2TokenizerFast.from_pretrained('gpt2')
        tokenizer.pad_token = tokenizer.eos_token
        
        # Create model
        vit_encoder = VisionEncoderViT(pretrained=True, proj_dim=640)
        hyena_decoder = HyenaCaptioner(
            vocab_size=len(tokenizer),
            d_model=640,
            n_layers=6,
            hyena_kernel=9,
            pad_token_id=tokenizer.pad_token_id
        )
        
        vit_encoder.to(device)
        hyena_decoder.to(device)
        
        # Get test data
        dataset = CocoCaptionDataset(
            img_root='data/coco/train2017',
            ann_file='data/coco/annotations/captions_train2017.json',
            tokenizer=tokenizer,
            max_len=77
        )
        
        subset = Subset(dataset, range(min(4, len(dataset))))
        loader = DataLoader(subset, batch_size=2, shuffle=False, num_workers=0)
        
        # Test forward pass
        batch = next(iter(loader))
        images, input_ids, _ = batch
        images = images.to(device)
        input_ids = input_ids.to(device)
        
        print("✅ Batch loaded to GPU")
        
        # Forward pass
        img_features = vit_encoder(images)
        print(f"✅ ViT forward: {img_features.shape}")
        
        logits = hyena_decoder(img_features, input_ids[:, :-1])
        print(f"✅ Hyena forward: {logits.shape}")
        
        return True
        
    except Exception as e:
        print(f"❌ Forward pass error: {e}")
        import traceback
        traceback.print_exc()
        return False

def main():
    print("🔍 COMPREHENSIVE DIAGNOSTIC")
    print("=" * 50)
    
    tests = [
        ("GPU", test_gpu),
        ("Imports", test_imports),
        ("Dataset Import", test_dataset),
        ("Model Creation", test_model_creation),
        ("Dataset Loading", test_dataset_loading),
        ("DataLoader", test_dataloader),
        ("Forward Pass", test_forward_pass)
    ]
    
    results = {}
    
    for test_name, test_func in tests:
        print(f"\n{'='*20} {test_name} {'='*20}")
        try:
            results[test_name] = test_func()
        except Exception as e:
            print(f"❌ Test {test_name} crashed: {e}")
            results[test_name] = False
        
        print(f"Result: {'✅ PASS' if results[test_name] else '❌ FAIL'}")
    
    print(f"\n{'='*50}")
    print("🔍 DIAGNOSTIC SUMMARY")
    print(f"{'='*50}")
    
    for test_name, passed in results.items():
        status = "✅ PASS" if passed else "❌ FAIL"
        print(f"{test_name:20}: {status}")
    
    all_passed = all(results.values())
    print(f"\nOverall: {'🎉 ALL TESTS PASSED' if all_passed else '⚠️ SOME TESTS FAILED'}")
    
    if all_passed:
        print("\n🚀 Everything works! The issue might be:")
        print("  1. Slow first batch processing (normal)")
        print("  2. Large dataset iteration")
        print("  3. CUDA kernel compilation")
        print("\n💡 Try reducing batch size or dataset size")
    else:
        print("\n🔧 Fix the failed tests before training")

if __name__ == "__main__":
    main()