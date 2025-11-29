#!/usr/bin/env python3
"""
🚀 QUICK QUALITY FIX - Use Pretrained BLIP-2 + Fine-tune
Get quality captions in 2-3 hours using proven pretrained model
"""

import torch
import torch.nn as nn
from transformers import Blip2Processor, Blip2ForConditionalGeneration
from PIL import Image
import os
from torchvision import transforms

def quick_quality_test():
    """Use pretrained BLIP-2 for immediate quality results"""
    print("🚀 QUICK QUALITY SOLUTION - Using Pretrained BLIP-2")
    print("=" * 60)
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Device: {device}")
    
    # Load pretrained BLIP-2
    print("📥 Loading pretrained BLIP-2...")
    processor = Blip2Processor.from_pretrained("Salesforce/blip2-opt-2.7b")
    model = Blip2ForConditionalGeneration.from_pretrained("Salesforce/blip2-opt-2.7b")
    model.to(device)
    
    print("✅ BLIP-2 loaded successfully!")
    
    # Test with sample images
    test_dirs = ['data/coco/val2017', 'data/coco/train2017']
    test_images = []
    
    for test_dir in test_dirs:
        if os.path.exists(test_dir):
            import glob
            images = glob.glob(os.path.join(test_dir, '*.jpg'))[:10]
            test_images.extend(images)
            if test_images:
                break
    
    if not test_images:
        print("❌ No test images found!")
        return
    
    print(f"📸 Testing BLIP-2 on {len(test_images)} images...")
    
    results = []
    for i, img_path in enumerate(test_images[:5]):
        try:
            print(f"\n📸 Image {i+1}: {os.path.basename(img_path)}")
            
            # Load image
            image = Image.open(img_path).convert('RGB')
            
            # Generate caption
            inputs = processor(image, return_tensors="pt").to(device)
            generated_ids = model.generate(**inputs, max_new_tokens=20)
            caption = processor.decode(generated_ids[0], skip_special_tokens=True)
            
            print(f"🎯 BLIP-2 Caption: {caption}")
            results.append({'image': img_path, 'caption': caption})
            
        except Exception as e:
            print(f"⚠️ Error: {e}")
    
    # Save results
    with open('blip2_quality_results.txt', 'w', encoding='utf-8') as f:
        f.write("BLIP-2 QUALITY CAPTIONS\n")
        f.write("=" * 40 + "\n\n")
        for result in results:
            f.write(f"Image: {result['image']}\n")
            f.write(f"Caption: {result['caption']}\n\n")
    
    print(f"\n✅ BLIP-2 results saved to 'blip2_quality_results.txt'")
    print("🏆 These are the quality captions you need for presentation!")

if __name__ == "__main__":
    quick_quality_test()