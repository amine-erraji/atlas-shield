"""Check that PyTorch can see your GPU. Run this first after installing.

    python scripts/check_gpu.py
"""

import torch

print("PyTorch version:", torch.__version__)
print("ROCm (HIP) version:", getattr(torch.version, "hip", None))
print("CUDA version:", torch.version.cuda)
ok = torch.cuda.is_available()  # True for AMD GPUs under ROCm too
print("GPU available:", ok)
if ok:
    print("GPU name:", torch.cuda.get_device_name(0))
    x = torch.randn(2048, 2048, device="cuda")
    y = x @ x
    torch.cuda.synchronize()
    print("Matrix multiply on GPU worked, result mean:", float(y.mean()))
else:
    print("No GPU. Feature extraction will run on CPU (slow but works).")
    print("On the RX 6800M under Linux, try: export HSA_OVERRIDE_GFX_VERSION=10.3.0")
