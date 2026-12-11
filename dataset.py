
import os
import numpy as np
import torch
import trimesh

from torch.utils.data import Dataset


class ModelNetDataset(Dataset):

    def __init__(self, root, split="train", num_points=1024):

        self.root = root
        self.split = split
        self.num_points = num_points

        self.samples = []

        # Récupérer les catégories
        self.classes = sorted([
            d for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d))
        ])

        self.class_to_idx = {
            name: i for i, name in enumerate(self.classes)
        }

        # Parcourir les catégories
        for category in self.classes:

            split_path = os.path.join(
                root, category, split
            )

            if not os.path.isdir(split_path):
                continue

            for filename in os.listdir(split_path):

                if filename.lower().endswith(".off"):

                    filepath = os.path.join(
                        split_path, filename
                    )

                    label = self.class_to_idx[category]

                    self.samples.append((filepath, label))

        print(f"Dataset {split}: {len(self.samples)} objets")
        print("Classes :", self.classes)

    def load_point_cloud(self, filepath):

        # Lire le modèle 3D
        mesh = trimesh.load(
            filepath,
            force="mesh"
        )

        # Échantillonner 1024 points sur la surface
        points, _ = trimesh.sample.sample_surface(
            mesh,
            self.num_points
        )

        points = np.asarray(
            points,
            dtype=np.float32
        )

        # Centrer l'objet
        points = points - np.mean(
            points,
            axis=0
        )

        # Normaliser
        max_distance = np.max(
            np.sqrt(
                np.sum(points ** 2, axis=1)
            )
        )

        points = points / (max_distance + 1e-8)

        return points

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):

        filepath, label = self.samples[index]

        points = self.load_point_cloud(filepath)

        points = torch.tensor(
            points,
            dtype=torch.float32
        )

        label = torch.tensor(
            label,
            dtype=torch.long
        )

        return points, label
