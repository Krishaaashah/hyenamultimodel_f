import sys
import os
import torch
from transformers import BertTokenizerFast
from models.captioner import HyenaCaptioner
from models.hyena import VisionEncoderViT

# Ensure the project directory is in the Python path
project_dir = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
sys.path.insert(0, project_dir)

# Initialize tokenizer
tokenizer = BertTokenizerFast.from_pretrained("bert-base-uncased")
vocab_size = tokenizer.vocab_size

# Initialize model
d_model = 512
encoder = VisionEncoderViT(pretrained=False, proj_dim=d_model)
encoder.proj = torch.nn.Linear(768, d_model)  # Match encoder output dim

decoder = HyenaCaptioner(
    vocab_size=vocab_size,
    d_model=d_model,
    n_layers=3,
    hyena_kernel=9,
    pad_token_id=tokenizer.pad_token_id
)

model = torch.nn.Module()
model.encoder = encoder
model.decoder = decoder

# Simulate input
img_feats = torch.randn(1, 768)  # Simulated encoder output
input_ids = torch.tensor([[101, 2009, 2001, 1037, 2204, 2154, 102]])  # "[CLS] it was a good day [SEP]"

# Generate caption
model.eval()
with torch.no_grad():
    output_ids = model.decoder.generate(img_feats, tokenizer, max_len=30)
    caption = tokenizer.decode(output_ids[0], skip_special_tokens=True)

print("Generated Caption:", caption)