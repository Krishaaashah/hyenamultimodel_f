import os
import sys
try:
    import torch
except Exception as e:
    torch = None
    print(f"torch import failed: {e}")
from transformers import BertTokenizerFast
from data.coco_dataset import CocoCaptionDataset

def main():
    print(f"Python executable: {sys.executable}")
    if torch is not None:
        try:
            print(f"torch version: {torch.__version__}, cuda_available={torch.cuda.is_available()}")
        except Exception as e:
            print(f"Error querying torch: {e}")
    else:
        print("torch is not importable in this environment")

    img_root = r"c:\Users\cl502_12\Desktop\hyenamultimodel_f\data\coco\train2017"
    ann = r"c:\Users\cl502_12\Desktop\hyenamultimodel_f\data\coco\annotations\captions_train2017.json"
    tokenizer = BertTokenizerFast.from_pretrained('bert-base-uncased')
    ds = CocoCaptionDataset(img_root, ann, tokenizer, transform=None, subset=100)
    print(f"Dataset length (subset): {len(ds)}")
    # Try a few samples
    for i in range(min(5, len(ds))):
        try:
            img_tensor, input_ids, img_path = ds[i]
        except Exception as e:
            print(f"Error loading sample {i}: {e}")
            continue
        print(f"Sample {i}: img tensor shape={getattr(img_tensor,'shape',None)}, input_ids shape={getattr(input_ids,'shape',None)}")
        # show the resolved image path if available
        if isinstance(img_path, str):
            print(f"Resolved path: {img_path}, exists={os.path.exists(img_path)}")

if __name__ == '__main__':
    main()
