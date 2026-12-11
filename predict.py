
import os
import torch
import numpy as np
import trimesh

from pointnet import PointNet


# =========================
# CONFIGURATION
# =========================

NUM_POINTS = 1024
NUM_CLASSES = 10

CLASSES = [
    "bathtub",
    "bed",
    "chair",
    "desk",
    "dresser",
    "monitor",
    "night_stand",
    "sofa",
    "table",
    "toilet"
]

DEVICE = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device :", DEVICE)


# =========================
# CHARGEMENT DU MODELE
# =========================

model = PointNet(num_classes=NUM_CLASSES).to(DEVICE)

model.load_state_dict(
    torch.load(
        "checkpoints/best_pointnet.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()

print("Modele PointNet charge avec succes !")


# =========================
# CHARGEMENT DU FICHIER 3D
# =========================

filepath = input(
    "\nEntrez le chemin complet du fichier 3D (.off) : "
)

if not os.path.isfile(filepath):
    raise FileNotFoundError("Fichier introuvable !")

if not filepath.lower().endswith(".off"):
    raise ValueError("Veuillez fournir un fichier .off")


# =========================
# TRANSFORMATION EN POINT CLOUD
# =========================

mesh = trimesh.load(filepath, force="mesh")

points, _ = trimesh.sample.sample_surface(
    mesh,
    NUM_POINTS
)

points = np.asarray(points, dtype=np.float32)

# Centrage
points = points - np.mean(points, axis=0)

# Normalisation
max_distance = np.max(
    np.sqrt(np.sum(points ** 2, axis=1))
)

points = points / (max_distance + 1e-8)

# Conversion en tenseur
points = torch.tensor(
    points,
    dtype=torch.float32
).unsqueeze(0).to(DEVICE)


# =========================
# PREDICTION
# =========================

with torch.no_grad():

    outputs, feature_matrix = model(points)

    probabilities = torch.softmax(
        outputs,
        dim=1
    )

    percentages = probabilities[0] * 100


# =========================
# AFFICHAGE DES RESULTATS
# =========================

results = []

for i, class_name in enumerate(CLASSES):

    percentage = percentages[i].item()

    results.append((class_name, percentage))

results.sort(key=lambda x: x[1], reverse=True)

print("\n================================")
print("       RESULTATS PREDICTION")
print("================================")

for class_name, percentage in results:

    print(f"{class_name:15s} : {percentage:.2f}%")

predicted_class = results[0][0]
confidence = results[0][1]

print("\n================================")
print("CLASSE PREDITE :", predicted_class.upper())
print(f"SCORE : {confidence:.2f}%")
print("================================")
