import torch
from models.captioner import HyenaCaptioner

def main():
    device = 'cpu'
    # small model for smoke test
    model = HyenaCaptioner(vocab_size=1000, d_model=64, n_layers=1, hyena_kernel=3, pad_token_id=0).to(device)
    B = 2
    N_img = 8
    T = 5
    img_feats = torch.randn(B, N_img, 64, device=device)
    input_ids = torch.randint(0, 1000, (B, T), device=device)
    out = model(img_feats, input_ids)
    print('forward output shape:', out.shape)

    # dummy tokenizer with required attrs
    DummyTok = type('DummyTok', (), {'cls_token_id': 0, 'pad_token_id': 0})
    ids = model.generate(img_feats, tokenizer=DummyTok(), max_len=10, device=device)
    print('generate output shape:', ids.shape)
    print('generate sample:', ids[0].tolist())

if __name__ == '__main__':
    main()
