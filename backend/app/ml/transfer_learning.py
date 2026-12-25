# Étape 1 : Imports et chargement du ResNet18 pré-entraîné

"""
transfer_learning.py — Définition du modèle ResNet18 pour Dattier Disease Detection

Charge ResNet18 pré-entraîné sur ImageNet et adapte la dernière couche
pour la classification en 9 classes de maladies/carences du palmier dattier.
"""

import torch
import torch.nn as nn
from torchvision import models
from torchvision.models import ResNet18_Weights

NUM_CLASSES = 9


def create_model(num_classes=NUM_CLASSES, pretrained=True, dropout_rate=0.3):
    """
    Crée un modèle ResNet18, pré-entraîné sur ImageNet si pretrained=True,
    avec la dernière couche adaptée au nombre de classes du projet,
    précédée d'un Dropout pour réduire l'overfitting.
    """
    weights = ResNet18_Weights.IMAGENET1K_V1 if pretrained else None
    model = models.resnet18(weights=weights)

    num_features = model.fc.in_features

    # Remplace la couche finale par Dropout + Linear (au lieu de Linear seul)
    model.fc = nn.Sequential(
        nn.Dropout(p=dropout_rate),
        nn.Linear(num_features, num_classes),
    )

    return model


def freeze_backbone(model, freeze=True):
    """
    Gèle ou dégèle toutes les couches du réseau SAUF la couche finale (fc).

    Args:
        model : le modèle ResNet18 (créé via create_model)
        freeze (bool) : True pour geler (phase warm-up),
                        False pour dégeler (phase fine-tuning)
    """
    for name, param in model.named_parameters():
        if "fc" not in name:  # on ne touche jamais à la couche finale
            param.requires_grad = not freeze

    n_trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_total = sum(p.numel() for p in model.parameters())
    print(f"Paramètres entraînables : {n_trainable:,} / {n_total:,} "
          f"({n_trainable/n_total*100:.1f}%)")

    return model
