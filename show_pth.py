import torch

ckpt = torch.load(
    r"D:\CoRe-master\experiments\CoRe_RT\MTL\test_run\best.pth",
    map_location="cpu"
)

print(ckpt.keys())

for k,v in ckpt.items():
    if not isinstance(v, dict):
        print(k, "=", v)