import sys
import importlib

print('python', sys.executable)
importlib.invalidate_caches()
try:
    import torch
    print('torch', torch.__version__, 'cuda', torch.cuda.is_available())
except Exception:
    import traceback
    traceback.print_exc()
    sys.exit(1)
