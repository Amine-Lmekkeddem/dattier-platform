# Étape 1 : Imports et constantes de normalisation

"""
preprocessing.py — Normalisation et augmentation des images pour Dattier Disease Detection

Ce module centralise toutes les transformations d'images appliquées
avant l'entraînement (normalisation) et pendant l'entraînement (augmentation).
Utilisé par dataset.py, jamais dupliqué ailleurs (notebooks, train.py
importent ce fichier).
"""

from torchvision import transforms

# ------------------------------------------------------------------
# Constantes de normalisation — statistiques ImageNet
# (obligatoire pour cohérence avec les poids pré-entraînés de ResNet18)
# ------------------------------------------------------------------
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# Taille d'entrée attendue par ResNet18
IMAGE_SIZE = 224


def get_train_transform():
    """
    Transformations appliquées aux images d'entraînement.
    Inclut l'augmentation de données (aléatoire à chaque appel) +
    la normalisation finale.
    """
    # Couleur de remplissage pour les zones vides créées par la rotation
    # (évite les coins noirs, qui introduiraient un signal parasite)
    fill_color = tuple(int(m * 255) for m in IMAGENET_MEAN)

    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.RandomHorizontalFlip(p=0.5),
        transforms.RandomRotation(degrees=15, fill=fill_color),
        transforms.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])


def get_val_test_transform():
    """
    Transformations appliquées aux images de validation/test.
    Aucune augmentation — seulement resize + normalisation,
    pour une évaluation fidèle et reproductible.
    """
    return transforms.Compose([
        transforms.Resize((IMAGE_SIZE, IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD),
    ])
