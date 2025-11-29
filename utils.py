import torch

def load_checkpoint(path, model, map_location="cpu"):
    try:
        ckpt = torch.load(path, map_location=map_location)
        state_dict = ckpt.get("model_state", ckpt.get("state_dict", ckpt))
        msg = model.load_state_dict(state_dict, strict=False)
        print(f"🔧 Loaded checkpoint with {len(msg.missing_keys)} missing "
              f"and {len(msg.unexpected_keys)} unexpected keys.")
        return model
    except Exception as e:
        print(f"⚠️ Checkpoint load failed: {e}")
        return model

def save_checkpoint(state, filename="checkpoint.pth.tar"):
    """Save the training model's state."""
    torch.save(state, filename)
