import torch
from pointnet import PointNet

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model = PointNet(num_classes=10).to(device)

model.load_state_dict(
    torch.load(
        "checkpoints/best_pointnet.pth",
        map_location=device,
        weights_only=True
    )
)

model.eval()

print("Modele charge avec succes !")