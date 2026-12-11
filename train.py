
import os
import csv
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from dataset import ModelNetDataset
from pointnet import PointNet


# =========================
# CONFIGURATION
# =========================

DATA_PATH = r"C:\Users\zineb\Downloads\ModelNet10\ModelNet10"

NUM_POINTS = 1024
NUM_CLASSES = 10
BATCH_SIZE = 16
EPOCHS = 20
LEARNING_RATE = 0.001

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Device :", DEVICE)

# =========================
# DATASET
# =========================

train_dataset = ModelNetDataset(
    root=DATA_PATH,
    split="train",
    num_points=NUM_POINTS
)

test_dataset = ModelNetDataset(
    root=DATA_PATH,
    split="test",
    num_points=NUM_POINTS
)

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    drop_last=True
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False,
    num_workers=0
)

# =========================
# MODELE
# =========================

model = PointNet(num_classes=NUM_CLASSES).to(DEVICE)

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=LEARNING_RATE
)

os.makedirs("checkpoints", exist_ok=True)

# =========================
# FICHIER CSV
# =========================

history_file = "training_history.csv"

with open(history_file, mode="w", newline="", encoding="utf-8") as file:
    writer = csv.writer(file)
    writer.writerow([
        "Epoch",
        "Train_Loss",
        "Train_Accuracy",
        "Test_Loss",
        "Test_Accuracy"
    ])

# =========================
# ENTRAINEMENT
# =========================

best_accuracy = 0.0

for epoch in range(EPOCHS):

    # ----- TRAIN -----

    model.train()

    train_loss = 0.0
    train_correct = 0
    train_total = 0

    for points, labels in train_loader:

        points = points.to(DEVICE)
        labels = labels.to(DEVICE)

        optimizer.zero_grad()

        outputs, feature_matrix = model(points)

        loss = criterion(outputs, labels)

        loss.backward()
        optimizer.step()

        train_loss += loss.item() * points.size(0)

        predictions = torch.argmax(outputs, dim=1)

        train_correct += (predictions == labels).sum().item()
        train_total += labels.size(0)

    train_loss = train_loss / train_total
    train_accuracy = train_correct / train_total

    # ----- TEST -----

    model.eval()

    test_loss = 0.0
    test_correct = 0
    test_total = 0

    with torch.no_grad():

        for points, labels in test_loader:

            points = points.to(DEVICE)
            labels = labels.to(DEVICE)

            outputs, feature_matrix = model(points)

            loss = criterion(outputs, labels)

            test_loss += loss.item() * points.size(0)

            predictions = torch.argmax(outputs, dim=1)

            test_correct += (predictions == labels).sum().item()
            test_total += labels.size(0)

    test_loss = test_loss / test_total
    test_accuracy = test_correct / test_total

    # ----- AFFICHAGE -----

    print(f"\nEpoch [{epoch + 1}/{EPOCHS}]")
    print(f"Train Loss      : {train_loss:.4f}")
    print(f"Train Accuracy  : {train_accuracy * 100:.2f}%")
    print(f"Test Loss       : {test_loss:.4f}")
    print(f"Test Accuracy   : {test_accuracy * 100:.2f}%")

    # ----- ENREGISTREMENT CSV -----

    with open(history_file, mode="a", newline="", encoding="utf-8") as file:
        writer = csv.writer(file)
        writer.writerow([
            epoch + 1,
            train_loss,
            train_accuracy,
            test_loss,
            test_accuracy
        ])

    # ----- SAUVEGARDE DU MEILLEUR MODELE -----

    if test_accuracy > best_accuracy:

        best_accuracy = test_accuracy

        torch.save(
            model.state_dict(),
            "checkpoints/best_pointnet.pth"
        )

        print("Meilleur modele sauvegarde !")

    print("Historique enregistre dans", history_file)

print("\nEntrainement termine !")
print(f"Meilleure accuracy : {best_accuracy * 100:.2f}%")
