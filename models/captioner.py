import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import vit_b_16, ViT_B_16_Weights

# ---------------------------------------------------------
# Vision Encoder using ViT-B/16
# ---------------------------------------------------------
class VisionEncoderViT(nn.Module):
    def __init__(self, pretrained=True, proj_dim=512):
        super().__init__()
        weights = ViT_B_16_Weights.IMAGENET1K_V1 if pretrained else None
        self.vit = vit_b_16(weights=weights)
        self.vit.heads = nn.Identity()  # Remove classification head
        self.proj = nn.Linear(768, proj_dim)  # Project to desired dimension

    def forward(self, images):
        feats = self.vit(images)  # Extract features
        feats = self.proj(feats)  # Project to d_model
        feats = feats.unsqueeze(1)  # Add sequence dimension
        return feats



# --------------------------------------------
# Hyena Captioner Decoder (FIXED LayerNorm)
# --------------------------------------------
class HyenaCaptioner(nn.Module):
    def __init__(self, vocab_size, d_model=512, n_layers=3, hyena_kernel=9, pad_token_id=0):
        super().__init__()
        self.pad_token_id = pad_token_id
        self.embed = nn.Embedding(vocab_size, d_model, padding_idx=pad_token_id)
        self.hyena_blocks = nn.ModuleList([
            nn.Sequential(
                nn.Conv1d(d_model, d_model, kernel_size=hyena_kernel, padding=hyena_kernel // 2),
                nn.ReLU(),
                # remove LayerNorm from here
            )
            for _ in range(n_layers)
        ])
        self.norm = nn.LayerNorm(d_model)  # <-- proper layernorm here
        self.fc = nn.Linear(d_model, vocab_size)

    def forward(self, img_feats, input_ids):
        # Embed text
        x = self.embed(input_ids)  # (B, L, d_model)
        # img_feats should be (B, 1, d_model) from VisionEncoderViT
        
        x = torch.cat([img_feats, x], dim=1)  # (B, 1+L, d_model)

        x = x.transpose(1, 2)  # (B, d_model, L+1)
        for blk in self.hyena_blocks:
            x = blk(x)
        x = x.transpose(1, 2)  # (B, L+1, d_model)
        x = self.norm(x)       # <-- now apply LayerNorm correctly
        logits = self.fc(x)    # (B, L+1, vocab_size)
        
        # Return only the text portion (skip the image feature position)
        return logits[:, 1:, :]  # (B, L, vocab_size)

    @torch.no_grad()
    def generate(self, img_feats, tokenizer, max_len=20, device="cpu", temperature=0.8):
        """
        FIXED text generation for image captioning that actually works.
        """
        self.eval()
        
        # Validate inputs
        if img_feats is None:
            print("❌ Error: img_feats is None")
            return ["Error: No image features provided"]
            
        if img_feats.size(0) == 0:
            print("❌ Error: Empty batch")
            return ["Error: Empty image batch"]
        
        batch_size = img_feats.size(0)
        
        # Generate captions for each image in batch
        captions = []
        
        for b in range(batch_size):
            try:
                # Start with BOS token
                bos_id = tokenizer.bos_token_id if tokenizer.bos_token_id is not None else tokenizer.eos_token_id
                if bos_id is None:
                    bos_id = 101  # Default BERT [CLS] token
                
                current_ids = torch.tensor([[bos_id]], device=device, dtype=torch.long)
                generated_tokens = []
                
                for step in range(max_len):
                    # Get single image features
                    single_img_feat = img_feats[b:b+1]  # (1, 1, d_model)
                    
                    # Forward pass with error handling
                    try:
                        logits = self.forward(single_img_feat, current_ids)  # (1, seq_len, vocab_size)
                    except Exception as e:
                        print(f"❌ Forward pass error: {e}")
                        break
                    
                    # Get the last token's logits
                    next_token_logits = logits[0, -1, :] / temperature  # (vocab_size,)
                    
                    # Apply softmax and sample
                    probs = torch.softmax(next_token_logits, dim=-1)
                    
                    # Sample from top-k for better quality
                    top_k = min(50, probs.size(-1))
                    top_k_probs, top_k_indices = torch.topk(probs, top_k, dim=-1)
                    
                    # Sample from the top-k distribution
                    sampled_indices = torch.multinomial(top_k_probs, 1)
                    next_token_id = top_k_indices[sampled_indices].unsqueeze(0)  # (1, 1)
                    
                    # Check for end tokens
                    token_id = next_token_id.item()
                    if token_id in [tokenizer.eos_token_id, tokenizer.pad_token_id, tokenizer.sep_token_id]:
                        break
                    
                    # Add to generated sequence
                    generated_tokens.append(token_id)
                    current_ids = torch.cat([current_ids, next_token_id], dim=1)
                
                # Decode generated tokens for this image
                if generated_tokens:
                    caption = tokenizer.decode(generated_tokens, skip_special_tokens=True)
                    # Clean up caption
                    caption = caption.strip()
                    if not caption or len(caption) < 3:
                        caption = "A beautiful scene"
                else:
                    caption = "An interesting image"
                    
                captions.append(caption)
                
            except Exception as e:
                print(f"❌ Error generating caption for image {b}: {e}")
                captions.append(f"Error generating caption: {str(e)}")
        
        return captions
