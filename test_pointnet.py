
import torch
from pointnet import PointNet

# Utiliser le CPU
device = torch.device("cpu")

# Création du modèle
model = PointNet(num_classes=10).to(device)

# Simuler un batch de 8 objets
points = torch.rand(8, 1024, 3).to(device)

# Passage dans le réseau
model.eval()

with torch.no_grad():
    predictions, feature_matrix = model(points)

# Afficher les résultats
print("========== TEST POINTNET ==========")

print("Dimension des points :", points.shape)

print("Dimension des prédictions :", predictions.shape)

print("Dimension Feature Transform :", feature_matrix.shape)

print("Nombre de paramètres :",
      sum(p.numel() for p in model.parameters()))

print("\nTest terminé avec succès !")
