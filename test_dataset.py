
from dataset import ModelNetDataset

DATA_PATH = r"C:\Users\zineb\Downloads\ModelNet10\ModelNet10"

dataset = ModelNetDataset(
    root=DATA_PATH,
    split="train",
    num_points=1024
)

print("\nNombre total d'objets :", len(dataset))

# Charger le premier objet
points, label = dataset[0]

print("\n========== RESULTAT ==========")

print("Dimension :", points.shape)

print("Label :", label.item())

print("Premiers points :")

print(points[:5])

print("\nType :", points.dtype)
