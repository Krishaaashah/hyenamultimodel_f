from models.captioner import HyenaCaptioner
import torch


from models.captioner import HyenaCaptioner
import torch
from transformers import BertTokenizerFast


def main():
    # use a fixed vocab size to avoid external downloads during this unit test
    vocab_size = 30522
    model = HyenaCaptioner(vocab_size=vocab_size, d_model=512)
    model.eval()
    B = 2
    ids = torch.randint(0, vocab_size, (B, 5))

    # case A: img_feats (B,1,512)
    imgA = torch.randn(B, 1, 512)
    outA = model(imgA, ids)
    print('outA', outA.shape)

    # case B: img_feats (B,512)
    imgB = torch.randn(B, 512)
    outB = model(imgB, ids)
    print('outB', outB.shape)

    # case C: img_feats (B,512,7,7)
    imgC = torch.randn(B, 512, 7, 7)
    outC = model(imgC, ids)
    print('outC', outC.shape)


if __name__ == '__main__':
    main()
