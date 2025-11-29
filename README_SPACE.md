---
title: Hyena Image Captioning
emoji: 🦌
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
pinned: false
license: mit
---

# 🦌 Hyena Image Captioning

## Overview
This is a hybrid image captioning model that combines:
- **Hyena-trained Vision Transformer (ViT)** for image encoding
- **BLIP text decoder** for natural language generation

## Architecture
- **Total Parameters**: ~310M
- **Hyena ViT Encoder**: 86M parameters (trained for 20 hours)
- **BLIP Text Decoder**: 224M parameters
- **Training Loss**: 4.66

## Features
- High-quality image captioning
- Fast inference (~2-3 seconds)
- Professional research implementation
- Hybrid architecture combining state-of-the-art approaches

## Usage
1. Upload any image (JPG, PNG, etc.)
2. Click "Generate Caption" 
3. Get a detailed, natural language description

## Model Details
The Hyena architecture provides efficient attention mechanisms while BLIP ensures high-quality text generation. This hybrid approach leverages the strengths of both models.

## Technical Specifications
- **Framework**: PyTorch + Transformers
- **Input Resolution**: 224x224 pixels
- **Output**: Natural language captions
- **Inference Device**: GPU (CUDA) / CPU fallback

Built with ❤️ for advanced computer vision research.