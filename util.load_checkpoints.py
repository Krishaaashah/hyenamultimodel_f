# utils.py
import torch

def load_checkpoint(path, model, map_location="cpu"):
    try:
        ckpt = torch.load(path, map_location=map_location)
        if "state_dict" in ckpt:
            ckpt = ckpt["state_dict"]

        model_dict = model.state_dict()
        filtered_dict = {k: v for k, v in ckpt.items() if k in model_dict and model_dict[k].shape == v.shape}
        print(f"⚙️ Loading {len(filtered_dict)} / {len(model_dict)} parameters (shape matched).")

        model_dict.update(filtered_dict)
        model.load_state_dict(model_dict)
        print("✅ Checkpoint loaded (partial match).")
    except Exception as e:
        print("⚠️ Checkpoint load failed:", e)
