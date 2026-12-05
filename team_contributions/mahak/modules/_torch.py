"""Lets prototype mode run without torch installed."""
try:
    import torch, torch.nn as nn
    HAS_TORCH = True
except ImportError:
    torch = None; HAS_TORCH = False
    class nn:  # minimal stub
        Module = object
