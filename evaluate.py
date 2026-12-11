
import torch
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from torch.utils.data import DataLoader
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

from dataset import ModelNetDataset
from pointnet import PointNet


# Configuration
DATA_PATH = r"C:\Users\zineb\Downloads\ModelNet10\ModelNet10"
NUM_POINTS = 1024
NUM_CLASSES = 10
BATCH_SIZE = 16

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device :", DEVICE)

# Charger le dataset de test
test_dataset = ModelNetDataset(
    root=DATA_PATH,
    split="test",
    num_points=NUM_POINTS
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# Charger le modèle sauvegardé
model = PointNet(num_classes=NUM_CLASSES).to(DEVICE)

model.load_state_dict(
    torch.load(
        "checkpoints/best_pointnet.pth",
        map_location=DEVICE,
        weights_only=True
    )
)

model.eval()
print("Modele charge avec succes !")

# Evaluation
all_predictions = []
all_labels = []

with torch.no_grad():
    for points, labels in test_loader:

        points = points.to(DEVICE)

        outputs, feature_matrix = model(points)

        predictions = torch.argmax(outputs, dim=1)

        all_predictions.extend(predictions.cpu().numpy())
        all_labels.extend(labels.numpy())

# Calcul des performances
accuracy = accuracy_score(all_labels, all_predictions)

print("\n========== RESULTATS ==========")
print(f"Accuracy globale : {accuracy * 100:.2f}%")

print("\n========== CLASSIFICATION REPORT ==========")

print(classification_report(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES)),
    target_names=test_dataset.classes,
    zero_division=0
))

# Matrice de confusion
cm = confusion_matrix(
    all_labels,
    all_predictions,
    labels=list(range(NUM_CLASSES))
)

plt.figure(figsize=(10, 8))

sns.heatmap(
    cm,
    annot=True,
    fmt="d",
    cmap="Blues",
    xticklabels=test_dataset.classes,
    yticklabels=test_dataset.classes
)

plt.xlabel("Prediction")
plt.ylabel("Vraie classe")
plt.title("Matrice de confusion - PointNet ModelNet10")
plt.tight_layout()

plt.savefig("confusion_matrix.png", dpi=300)
plt.show()

print("\nMatrice sauvegardee dans confusion_matrix.png")
