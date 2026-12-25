"""
ood_detection.py — Détection d'images hors-distribution (Open-Set Recognition)
pour Dattier Disease Detection.

Combine deux signaux indépendants pour juger si une image soumise au modèle
appartient réellement au domaine d'entraînement (palmier dattier) :
  1. Distance de Mahalanobis dans un espace de features réduit par PCA
     (position de l'image par rapport aux 9 classes connues).
  2. Confiance softmax (Maximum Softmax Probability) du modèle.

Une image est rejetée (jugée hors-distribution) si au moins un des deux
signaux est suspect — logique volontairement prudente.

Note : ce fichier contient aussi les fonctions utilisées pour CALIBRER les
seuils (compute_class_centroids, fit_pca, ...) lors de l'entraînement.
Elles ne sont pas appelées en production, mais restées ici à l'identique
pour garder ce module comme référence unique et éviter toute divergence
avec le pipeline d'entraînement documenté dans le rapport.
"""

import torch
import torch.nn.functional as F


# ======================================================================
# 1. Extraction des features (vecteur 512-dim, juste avant la couche fc)
# ======================================================================

class FeatureExtractor:
    """
    Capture les features de la couche pénultième (512-dim, avant fc)
    via un forward hook, sans modifier l'architecture du modèle.
    """
    def __init__(self, model):
        self.model = model
        self.features = None
        self._handle = self.model.avgpool.register_forward_hook(self._save_features)

    def _save_features(self, module, input, output):
        # output shape : [batch, 512, 1, 1] -> aplati en [batch, 512]
        self.features = output.detach().squeeze(-1).squeeze(-1)

    def remove(self):
        """Retire le hook (indispensable en API : detect_ood_combined est appelé à
        chaque requête et empilerait sinon un hook de plus à chaque image)."""
        self._handle.remove()

    def extract(self, input_tensor):
        """Fait un forward pass et retourne le vecteur de features 512-dim."""
        with torch.no_grad():
            self.model(input_tensor)
        return self.features


# ======================================================================
# 2. Centroïdes de référence par classe (calculés une fois sur le train set)
# ======================================================================

def compute_class_centroids(model, dataloader, device, num_classes):
    """
    Calcule le centroïde (vecteur moyen de features 512-dim) de chaque classe,
    à partir du train set (sans augmentation).

    Returns:
        centroids : tensor [num_classes, 512]
        all_features : tensor [N, 512]
        all_labels : tensor [N]
    """
    extractor = FeatureExtractor(model)
    model.eval()

    all_features = []
    all_labels = []

    try:
        with torch.no_grad():
            for images, labels in dataloader:
                images = images.to(device)
                features = extractor.extract(images)
                all_features.append(features.cpu())
                all_labels.append(labels)
    finally:
        extractor.remove()

    all_features = torch.cat(all_features, dim=0)
    all_labels = torch.cat(all_labels, dim=0)

    centroids = torch.zeros(num_classes, all_features.shape[1])
    for class_idx in range(num_classes):
        class_mask = all_labels == class_idx
        centroids[class_idx] = all_features[class_mask].mean(dim=0)

    return centroids, all_features, all_labels


# ======================================================================
# 3. Réduction de dimensionnalité (PCA) — nécessaire pour stabiliser
#    l'estimation de la covariance (512 dims >> 1805 images sinon)
# ======================================================================

def fit_pca(all_features, n_components=50):
    """
    Réduit la dimensionnalité des features (512 -> n_components) via PCA.
    Nécessaire car estimer une covariance fiable sur 512 dimensions
    demanderait beaucoup plus d'images que les ~1800 disponibles.
    """
    mean = all_features.mean(dim=0, keepdim=True)
    centered = all_features - mean

    U, S, Vt = torch.linalg.svd(centered, full_matrices=False)
    components = Vt[:n_components]  # [n_components, 512]

    return {"mean": mean, "components": components}


def apply_pca(features, pca):
    """Projette des features dans l'espace réduit par la PCA."""
    centered = features - pca["mean"]
    return centered @ pca["components"].T


# ======================================================================
# 4. Covariance partagée + distance de Mahalanobis (espace réduit)
# ======================================================================

def compute_shared_covariance(features_reduced, all_labels, centroids_reduced, epsilon=1e-3):
    """
    Calcule une matrice de covariance partagée entre toutes les classes
    (tied covariance), dans l'espace réduit par PCA. Chaque image est
    centrée par rapport au centroïde de SA classe avant combinaison.
    """
    centered_features = torch.zeros_like(features_reduced)

    for class_idx in range(centroids_reduced.shape[0]):
        class_mask = all_labels == class_idx
        centered_features[class_mask] = features_reduced[class_mask] - centroids_reduced[class_idx]

    covariance = torch.cov(centered_features.T)
    covariance += epsilon * torch.eye(covariance.shape[0])

    inv_covariance = torch.linalg.inv(covariance)
    return inv_covariance


def mahalanobis_distance(x, mean, inv_covariance):
    """Distance de Mahalanobis entre un vecteur x et une moyenne (centroïde)."""
    diff = (x - mean).unsqueeze(0)
    dist_sq = diff @ inv_covariance @ diff.T
    return torch.sqrt(dist_sq.squeeze())


def compute_distance_threshold(features_reduced, all_labels, centroids_reduced, inv_covariance, percentile=95):
    """
    Calibre un seuil de distance de Mahalanobis par classe, à partir
    de la distribution des distances observées sur le train set.
    """
    num_classes = centroids_reduced.shape[0]
    thresholds = torch.zeros(num_classes)
    distances_per_class = {}

    for class_idx in range(num_classes):
        class_mask = all_labels == class_idx
        class_features = features_reduced[class_mask]

        distances = torch.tensor([
            mahalanobis_distance(feat, centroids_reduced[class_idx], inv_covariance)
            for feat in class_features
        ])

        distances_per_class[class_idx] = distances
        thresholds[class_idx] = torch.quantile(distances, percentile / 100.0)

    return thresholds, distances_per_class


# ======================================================================
# 5. Confiance softmax (Maximum Softmax Probability)
# ======================================================================

def compute_msp_threshold(model, dataloader, device, percentile=5):
    """
    Calibre un seuil de confiance (Maximum Softmax Probability) à partir
    des prédictions correctes sur le train set. percentile=5 signifie :
    95% des bonnes prédictions ont une confiance au-dessus de ce seuil.
    """
    model.eval()
    correct_confidences = []

    with torch.no_grad():
        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)
            probs = F.softmax(model(images), dim=1)
            max_probs, preds = probs.max(dim=1)

            correct_mask = preds == labels
            correct_confidences.extend(max_probs[correct_mask].cpu().tolist())

    correct_confidences = torch.tensor(correct_confidences)
    threshold = torch.quantile(correct_confidences, percentile / 100.0)
    return threshold.item()


# ======================================================================
# 6. Détection finale — combinaison des deux signaux
# ======================================================================

def detect_ood_combined(model, image_tensor, centroids_reduced, thresholds_reduced,
                          inv_covariance, pca, msp_threshold, device, class_names):
    """
    Détection OOD combinant distance de Mahalanobis (espace réduit PCA)
    et confiance softmax (MSP). Rejette l'image (is_ood=True) si AU MOINS
    UN des deux signaux est suspect — logique volontairement prudente.

    Args:
        image_tensor : image préprocessée, shape [3, 224, 224] (sans batch)

    Returns:
        dict avec le détail des deux signaux et la décision finale
    """
    extractor = FeatureExtractor(model)
    model.eval()

    input_tensor = image_tensor.unsqueeze(0).to(device)

    with torch.no_grad():
        logits = model(input_tensor)
        probs = F.softmax(logits, dim=1)
        confidence, predicted_idx = probs.max(dim=1)
        confidence = confidence.item()
        predicted_idx = predicted_idx.item()

    try:
        features = extractor.extract(input_tensor).cpu()
    finally:
        extractor.remove()
    features_reduced = apply_pca(features, pca).squeeze(0)

    distances = torch.tensor([
        mahalanobis_distance(features_reduced, centroids_reduced[i], inv_covariance)
        for i in range(centroids_reduced.shape[0])
    ])
    nearest_idx = int(distances.argmin())
    nearest_distance = distances[nearest_idx].item()
    nearest_threshold = thresholds_reduced[nearest_idx].item()
    distance_ratio = nearest_distance / nearest_threshold

    distance_suspect = nearest_distance > nearest_threshold
    confidence_suspect = confidence < msp_threshold

    is_ood = distance_suspect or confidence_suspect

    return {
        "is_ood": is_ood,
        "predicted_class": class_names[predicted_idx],
        "confidence": confidence,
        "msp_threshold": msp_threshold,
        "confidence_suspect": confidence_suspect,
        "nearest_class": class_names[nearest_idx],
        "distance_ratio": distance_ratio,
        "distance_suspect": distance_suspect,
    }
