"""
# HyenaMultimodal Image Captioner

Project files and instructions to run training, evaluation, and the simple web demo.

Requirements:
- Python 3.9+
- GPU + CUDA (recommended)

See requirements.txt for Python packages.

Files:
- app.py                # Flask web demo for upload + caption generation
- models/hyena.py       # Hyena block / small Hyena operator
- models/captioner.py   # ViT encoder + Transformer decoder + Hyena fusion
- data/coco_dataset.py  # COCO data loader and tokenizer wrapper
- train.py              # Training script (fast-finetune recipe)
- evaluate.py           # COCO caption evaluation script
- utils.py              # common helpers (save/load, beam search)
- requirements.txt
- run_demo.sh           # helper script to run demo

Quick start (local):
1. pip install -r requirements.txt
2. Download COCO 2017 images and annotations, place under ./data/coco
3. Train a quick run (subset):
   python train.py --img_root ./data/coco/train2017 --train_ann ./data/coco/annotations/captions_train2017.json --subset 20000
4. Run demo server:
   python app.py --checkpoint runs/latest.pth --port 5000

"""
