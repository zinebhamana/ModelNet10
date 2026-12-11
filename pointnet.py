
import torch
import torch.nn as nn
import torch.nn.functional as F


# ==========================================
# 1. T-NET : ALIGNEMENT DES POINTS
# ==========================================

class TNet(nn.Module):

    def __init__(self, k=3):
        super(TNet, self).__init__()

        self.k = k

        # Couches convolutives partagées
        self.conv1 = nn.Conv1d(k, 64, 1)
        self.conv2 = nn.Conv1d(64, 128, 1)
        self.conv3 = nn.Conv1d(128, 1024, 1)

        # Batch Normalization
        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(128)
        self.bn3 = nn.BatchNorm1d(1024)

        # Couches fully connected
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, k * k)

        self.bn4 = nn.BatchNorm1d(512)
        self.bn5 = nn.BatchNorm1d(256)

    def forward(self, x):

        batch_size = x.size(0)

        # Extraction des caractéristiques
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = F.relu(self.bn3(self.conv3(x)))

        # Max pooling global
        x = torch.max(x, 2)[0]

        # Fully connected
        x = F.relu(self.bn4(self.fc1(x)))
        x = F.relu(self.bn5(self.fc2(x)))

        x = self.fc3(x)

        # Initialisation proche de la matrice identité
        identity = torch.eye(
            self.k,
            device=x.device
        ).view(1, self.k * self.k).repeat(batch_size, 1)

        x = x + identity

        # Matrice de transformation
        x = x.view(batch_size, self.k, self.k)

        return x


# ==========================================
# 2. MODELE PRINCIPAL POINTNET
# ==========================================

class PointNet(nn.Module):

    def __init__(self, num_classes=10):

        super(PointNet, self).__init__()

        # Input Transform : matrice 3x3
        self.input_transform = TNet(k=3)

        # Première extraction des caractéristiques
        self.conv1 = nn.Conv1d(3, 64, 1)
        self.conv2 = nn.Conv1d(64, 64, 1)

        self.bn1 = nn.BatchNorm1d(64)
        self.bn2 = nn.BatchNorm1d(64)

        # Feature Transform : matrice 64x64
        self.feature_transform = TNet(k=64)

        # Deuxième extraction des caractéristiques
        self.conv3 = nn.Conv1d(64, 64, 1)
        self.conv4 = nn.Conv1d(64, 128, 1)
        self.conv5 = nn.Conv1d(128, 1024, 1)

        self.bn3 = nn.BatchNorm1d(64)
        self.bn4 = nn.BatchNorm1d(128)
        self.bn5 = nn.BatchNorm1d(1024)

        # Couches de classification
        self.fc1 = nn.Linear(1024, 512)
        self.fc2 = nn.Linear(512, 256)
        self.fc3 = nn.Linear(256, num_classes)

        self.bn6 = nn.BatchNorm1d(512)
        self.bn7 = nn.BatchNorm1d(256)

        self.dropout = nn.Dropout(p=0.3)

    def forward(self, x):

        # x : (batch_size, 1024, 3)

        # Passage au format Conv1d
        x = x.transpose(2, 1)

        # ==================================
        # Input Transform
        # ==================================

        input_matrix = self.input_transform(x)

        x = torch.bmm(input_matrix, x)

        # ==================================
        # Shared MLP
        # ==================================

        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))

        # ==================================
        # Feature Transform
        # ==================================

        feature_matrix = self.feature_transform(x)

        x = torch.bmm(feature_matrix, x)

        # ==================================
        # Extraction des caractéristiques
        # ==================================

        x = F.relu(self.bn3(self.conv3(x)))
        x = F.relu(self.bn4(self.conv4(x)))
        x = F.relu(self.bn5(self.conv5(x)))

        # ==================================
        # Global Max Pooling
        # ==================================

        x = torch.max(x, 2)[0]

        # ==================================
        # Classification
        # ==================================

        x = F.relu(self.bn6(self.fc1(x)))

        x = self.dropout(x)

        x = F.relu(self.bn7(self.fc2(x)))

        x = self.dropout(x)

        x = self.fc3(x)

        return x, feature_matrix
