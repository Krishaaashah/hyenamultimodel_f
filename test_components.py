#!/usr/bin/env python3
"""
Quick test to verify GPU training can start
"""
import os
os.environ['KMP_DUPLICATE_LIB_OK'] = 'TRUE'
import torch
import sys

# Add current directory to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

print("🔍 Testing GPU training components...")

# Test 1: GPU availability
print(f"1. GPU Available: {torch.cuda.is_available()}")
if torch.cuda.is_available():
    print(f"   GPU: {torch.cuda.get_device_name(0)}")

# Test 2: Import models
try:
    from models.captioner import VisionEncoderViT, HyenaCaptioner
    print("2. ✅ Models imported successfully")
except Exception as e:
    print(f"2. ❌ Model import failed: {e}")
    sys.exit(1)

# Test 3: Import dataset
try:
    from data.coco_dataset import CocoCaptionDataset
    print("3. ✅ Dataset imported successfully")
except Exception as e:
    print(f"3. ❌ Dataset import failed: {e}")
    sys.exit(1)

# Test 4: Create small dataset
try:
    dataset = CocoCaptionDataset(
        'data/coco/train2017', 
        'data/coco/annotations/captions_train2017.filtered.json', 
        subset_size=10
    )
    print(f"4. ✅ Dataset created with {len(dataset)} samples")
except Exception as e:
    print(f"4. ❌ Dataset creation failed: {e}")
    sys.exit(1)

# Test 5: Create models
try:
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    vision_encoder = VisionEncoderViT(d_model=512, device=device)
    hyena_captioner = HyenaCaptioner(
        vocab_size=dataset.tokenizer.vocab_size,
        d_model=512,
        n_layers=3,
        device=device
    )
    vision_encoder = vision_encoder.to(device)
    hyena_captioner = hyena_captioner.to(device)
    print("5. ✅ Models created and moved to GPU")
except Exception as e:
    print(f"5. ❌ Model creation failed: {e}")
    sys.exit(1)

print("🎉 All components working! Ready for training.")
print("Now run: python windows_gpu_train.py --epochs 2 --batch_size 16 --subset 500")