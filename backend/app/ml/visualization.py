"""
visualization.py — Grad-CAM pour Dattier Disease Detection (version API)

Version allégée du fichier original : conserve uniquement la classe GradCAM
et denormalize_image, nécessaires pour générer une image Grad-CAM en
production. Les fonctions d'affichage interactif (show_gradcam,
show_failure_analysis, basées sur matplotlib.pyplot.show()) ont été
retirées : elles n'ont pas de sens dans un contexte serveur/API et
matplotlib est une dépendance lourde et inutile ici (l'app backend colore
la heatmap avec cv2.applyColorMap à la place — voir app/ml/inference.py).
Le fichier original complet (avec show_gradcam et show_failure_analysis)
reste la référence pour l'analyse en notebook.
"""

import torch
import torch.nn.functional as F


class GradCAM:
    """
    Implémente Grad-CAM pour un modèle CNN (ici, ResNet18).
    Capture les activations et gradients de la dernière couche
    convolutionnelle pour produire une heatmap d'attention.
    """

    def __init__(self, model, target_layer):
        """
        Args:
            model : le modèle PyTorch (déjà chargé avec ses poids, en mode eval)
            target_layer : la couche convolutionnelle à observer
                            (pour ResNet18 : model.layer4[-1], le dernier bloc conv)
        """
        self.model = model
        self.target_layer = target_layer
        self.activations = None
        self.gradients = None
        self._hooks_registered = False

    def _save_activation(self, module, input, output):
        """Hook forward : capture les activations de la couche cible."""
        self.activations = output.detach()

    def _save_gradient(self, module, grad_input, grad_output):
        """Hook backward : capture les gradients qui traversent la couche cible."""
        self.gradients = grad_output[0].detach()

    def _register_hooks(self):
        """Attache les hooks à la couche cible (une seule fois : en API, generate()
        est appelé à chaque requête, et des hooks empilés fuiraient en mémoire)."""
        if self._hooks_registered:
            return
        self._hooks_registered = True
        self.target_layer.register_forward_hook(self._save_activation)
        self.target_layer.register_full_backward_hook(self._save_gradient)

    def generate(self, input_tensor, target_class=None):
        """
        Génère la heatmap Grad-CAM pour une image donnée.

        Args:
            input_tensor : image préprocessée, shape [1, 3, 224, 224]
                            (batch de 1 image, déjà normalisée)
            target_class : indice de la classe à expliquer.
                            Si None, utilise la classe prédite par le modèle.

        Returns:
            heatmap : carte 2D numpy, valeurs entre 0 et 1
            predicted_class : indice de la classe prédite par le modèle
        """
        self._register_hooks()

        # 1. Forward pass
        self.model.zero_grad()
        output = self.model(input_tensor)  # shape [1, num_classes]
        predicted_class = output.argmax(dim=1).item()

        # 2. Choix de la classe cible
        if target_class is None:
            target_class = predicted_class

        # 3. Backward pass ciblé sur le score de cette classe uniquement
        score = output[0, target_class]
        score.backward()

        # 4. Poids : moyenne globale des gradients par canal
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)

        # 5. Combinaison pondérée des activations
        weighted_activations = (weights * self.activations).sum(dim=1, keepdim=True)

        # 6. ReLU — on ne garde que les contributions positives
        heatmap = F.relu(weighted_activations)

        # 7. Normalisation entre 0 et 1
        heatmap = heatmap.squeeze().cpu().numpy()
        if heatmap.max() > 0:
            heatmap = heatmap / heatmap.max()

        return heatmap, predicted_class


def denormalize_image(tensor, mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]):
    """Inverse la normalisation ImageNet pour affichage (valeurs 0-1)."""
    tensor = tensor.clone().cpu()
    for t, m, s in zip(tensor, mean, std):
        t.mul_(s).add_(m)
    return torch.clamp(tensor, 0, 1).permute(1, 2, 0).numpy()
