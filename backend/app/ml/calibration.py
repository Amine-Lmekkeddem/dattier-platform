#  Étape 1 : Mesurer le problème avant de le corriger — calcul de l'ECE

"""
calibration.py — Calibration de la confiance du modèle (Temperature Scaling)
pour Dattier Disease Detection.

Objectif : rendre le score de confiance affiché à l'utilisateur plus fidèle
à la vraie fiabilité du modèle, sans modifier la prédiction elle-même.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np


def compute_ece(confidences, predictions, labels, n_bins=10):
    """
    Calcule l'Expected Calibration Error (ECE) : écart moyen, pondéré par
    la taille de chaque tranche, entre la confiance annoncée par le modèle
    et son accuracy réellement observée.

    Args:
        confidences : array des confiances (probabilité max) par prédiction
        predictions : array des classes prédites
        labels : array des vraies classes
        n_bins : nombre de tranches de confiance (0-10%, 10-20%, etc.)

    Returns:
        float : ECE (0 = parfaitement calibré, plus haut = moins fiable)
    """
    confidences = np.array(confidences)
    predictions = np.array(predictions)
    labels = np.array(labels)
    accuracies = (predictions == labels).astype(float)

    bin_boundaries = np.linspace(0, 1, n_bins + 1)
    ece = 0.0

    for i in range(n_bins):
        lower, upper = bin_boundaries[i], bin_boundaries[i + 1]
        in_bin = (confidences > lower) & (confidences <= upper)
        prop_in_bin = in_bin.mean()

        if prop_in_bin > 0:
            acc_in_bin = accuracies[in_bin].mean()
            conf_in_bin = confidences[in_bin].mean()
            ece += np.abs(acc_in_bin - conf_in_bin) * prop_in_bin

    return ece


def fit_temperature(model, dataloader, device):
    """
    Trouve la température optimale T qui minimise la NLL sur le
    validation set, améliorant la calibration de la confiance sans
    modifier les prédictions du modèle.

    Returns:
        float : la température optimale trouvée
    """
    model.eval()

    all_logits = []
    all_labels = []

    with torch.no_grad():
        for images, labels in dataloader:
            images = images.to(device)
            logits = model(images)
            all_logits.append(logits.cpu())
            all_labels.append(labels)

    all_logits = torch.cat(all_logits)
    all_labels = torch.cat(all_labels)

    # Paramètre de température à optimiser (initialisé à 1.0 = neutre)
    temperature = nn.Parameter(torch.ones(1) * 1.0)

    optimizer = torch.optim.LBFGS([temperature], lr=0.01, max_iter=50)
    nll_criterion = nn.CrossEntropyLoss()

    def eval_loss():
        optimizer.zero_grad()
        scaled_logits = all_logits / temperature
        loss = nll_criterion(scaled_logits, all_labels)
        loss.backward()
        return loss

    optimizer.step(eval_loss)

    return temperature.item()


def apply_temperature(logits, temperature):
    """
    Convertit des logits bruts en probabilités calibrées, via division
    par la température apprise puis softmax.

    Args:
        logits : tensor de scores bruts du modèle, shape [batch, num_classes]
        temperature : float, la température optimale (depuis fit_temperature)

    Returns:
        tensor de probabilités calibrées, shape [batch, num_classes]
    """
    scaled_logits = logits / temperature
    return F.softmax(scaled_logits, dim=1)
