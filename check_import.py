# check_import.py
import importlib, sys, inspect

# Try to import your captioner module and print where it was loaded from and the projection layer details
if 'models.captioner' in sys.modules:
    importlib.reload(sys.modules['models.captioner'])

import models.captioner as cap
print(">> captioner module file:", getattr(cap, '__file__', 'NO FILE ATTRIBUTE'))
VisionEncoderViT = getattr(cap, 'VisionEncoderViT', None)
print(">> VisionEncoderViT found:", bool(VisionEncoderViT))
if VisionEncoderViT is not None:
    print(">> Location of class definition:", inspect.getsourcefile(VisionEncoderViT))
    # instantiate with no pretrained to avoid download (safe check)
    try:
        m = VisionEncoderViT(pretrained=False, proj_dim=512)
        print(">> proj layer:", m.proj)
        print(">> proj in_features:", m.proj.in_features)
    except Exception as e:
        print(">> instantiation error (ok):", e)
