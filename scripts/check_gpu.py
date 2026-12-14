#!/usr/bin/env python3
import sys

try:
    import torch
except ImportError:
    print("PyTorch is missing. Install the CUDA-enabled PyTorch build for this server.")
    sys.exit(1)

print(f"PyTorch: {torch.__version__}")
print(f"PyTorch CUDA runtime: {torch.version.cuda}")
print(f"CUDA available: {torch.cuda.is_available()}")

if not torch.cuda.is_available():
    print("No CUDA device is visible to PyTorch.")
    sys.exit(1)

for index in range(torch.cuda.device_count()):
    props = torch.cuda.get_device_properties(index)
    print(
        f"GPU {index}: {props.name}; "
        f"VRAM {props.total_memory / 1024**3:.1f} GiB; "
        f"bf16={torch.cuda.is_bf16_supported()}"
    )

device = torch.device("cuda:0")
x = torch.randn((512, 512), device=device, dtype=torch.float16)
y = x @ x
torch.cuda.synchronize()
print(f"CUDA smoke test passed; result shape={tuple(y.shape)}")
