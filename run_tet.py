import torch
from transformers import BertTokenizerFast
from models.captioner import HyenaCaptioner


def main():
    device = 'cuda' if torch.cuda.is_available() else 'cpu'
    tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
    vocab_size = tokenizer.vocab_size

    # instantiate a small decoder matching expected d_model
    d_model = 512
    decoder = HyenaCaptioner(vocab_size=vocab_size, d_model=d_model)
    decoder.to(device)

    # create a dummy image feature tensor (B, N_img, D)
    img_feats = torch.randn(1, 1, d_model, device=device)
    ids = decoder.generate(img_feats, tokenizer, max_len=20, device=device)
    # ids is tensor of token ids; decode to text
    decoded = tokenizer.decode(ids[0].cpu().tolist(), skip_special_tokens=True)
    print("Generated:", decoded)

if __name__ == '__main__':
    main()
