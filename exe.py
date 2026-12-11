import torch

checkpoint = torch.load(
    r"C:\Users\zineb\PycharmProjects\ModelNet10\checkpoints\best_pointnet.pth",
    map_location="cpu",
    weights_only=True
)

print(type(checkpoint))
print(checkpoint.keys() if isinstance(checkpoint, dict) else checkpoint)