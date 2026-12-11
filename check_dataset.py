
import os

# Chemin de ton dataset
DATA_PATH = r"C:\Users\zineb\Downloads\ModelNet10\ModelNet10"

print("=" * 50)
print("VERIFICATION DU DATASET MODELNET10")
print("=" * 50)

# Vérifier que le chemin existe
if not os.path.exists(DATA_PATH):
    print("ERREUR : Dataset introuvable !")
    exit()

print("\nDataset trouve :", DATA_PATH)

# Afficher les dossiers principaux
categories = [
    d for d in os.listdir(DATA_PATH)
    if os.path.isdir(os.path.join(DATA_PATH, d))
]

print("\nDossiers principaux :")
print(categories)

total = 0

# Parcourir chaque catégorie
for category in sorted(categories):

    category_path = os.path.join(DATA_PATH, category)

    print("\nCategorie :", category)

    for split in ["train", "test"]:

        split_path = os.path.join(category_path, split)

        if os.path.isdir(split_path):

            files = [
                f for f in os.listdir(split_path)
                if f.lower().endswith(".off")
            ]

            print(f"  {split} : {len(files)} fichiers OFF")

            total += len(files)

        else:
            print(f"  {split} : dossier absent")

print("\n" + "=" * 50)
print("TOTAL DES FICHIERS OFF :", total)
print("=" * 50)
