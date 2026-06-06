import torch

ckpt = torch.load(
    r"D:\CoRe-master\experiments\CoRe_RT\MTL\test_run\best.pth",
    map_location="cpu"
)

print("Best Epoch =", ckpt["epoch_best"])
print("Best SRC =", ckpt["rho_best"])
print("Best L2 =", ckpt["L2_min"])
print("Best RL2 =", ckpt["RL2_min"])