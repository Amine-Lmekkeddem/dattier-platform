"""
inference.py — Moteur d'inférence pour Dattier Disease Detection

Reproduit exactement le pipeline validé dans streamlit_app.py :
  1. Contrôle qualité technique de l'image (netteté, exposition)
  2. Détection hors-distribution (Mahalanobis + MSP)
  3. Classification avec confiance calibrée (Temperature Scaling)
  4. Génération de la visualisation Grad-CAM

Les artefacts (modèle, référence OOD, seuils qualité, température) sont
chargés UNE SEULE FOIS, à la création de l'InferenceEngine (donc au
démarrage de l'API — voir app/main.py), et jamais à chaque requête.
"""

import json
import pickle
from pathlib import Path

import cv2
import numpy as np
import torch

from app.ml.calibration import apply_temperature
from app.ml.image_quality import check_image_quality
from app.ml.ood_detection import detect_ood_combined
from app.ml.preprocessing import get_val_test_transform
from app.ml.transfer_learning import create_model
from app.ml.visualization import GradCAM, denormalize_image

ARTIFACTS_DIR = Path(__file__).parent / "artifacts"
MODEL_PATH = ARTIFACTS_DIR / "best_model.pt"
OOD_REFERENCE_PATH = ARTIFACTS_DIR / "ood_reference.pt"
QUALITY_THRESHOLDS_PATH = ARTIFACTS_DIR / "quality_thresholds.pkl"
TEMPERATURE_PATH = ARTIFACTS_DIR / "temperature.json"

# Même ordre que dans streamlit_app.py — l'ordre doit être identique à
# celui utilisé à l'entraînement (le modèle prédit un indice, pas un nom).
CLASS_NAMES = [
    "black_scorch",
    "fusarium_wilt_bayoud",
    "healthy",
    "leaf_spots",
    "magnesium_deficiency",
    "manganese_deficiency",
    "parlatoria_blanca",
    "potassium_deficiency",
    "rachis_blight",
]

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class InferenceEngine:
    """
    Encapsule le modèle et tous les artefacts nécessaires au diagnostic.
    Une seule instance est créée au démarrage de l'API (voir get_inference_engine).
    """

    def __init__(self):
        self._check_artifacts_exist()

        self.transform = get_val_test_transform()
        self.model = self._load_model()
        self.ood_ref = self._load_ood_reference()
        self.quality_thresholds = self._load_quality_thresholds()
        self.temperature = self._load_temperature()
        self.gradcam = GradCAM(self.model, self.model.layer4[-1])

    @staticmethod
    def _check_artifacts_exist():
        missing = [
            p.name for p in
            [MODEL_PATH, OOD_REFERENCE_PATH, QUALITY_THRESHOLDS_PATH, TEMPERATURE_PATH]
            if not p.exists()
        ]
        if missing:
            raise FileNotFoundError(
                f"Artefacts manquants dans {ARTIFACTS_DIR} : {missing}. "
                "Copie les 4 fichiers du modèle entraîné avant de démarrer l'API "
                "(voir backend/app/ml/artifacts/README.md)."
            )

    def _load_model(self):
        model = create_model(num_classes=len(CLASS_NAMES), pretrained=False)
        state_dict = torch.load(MODEL_PATH, map_location=DEVICE, weights_only=True)
        model.load_state_dict(state_dict)
        model = model.to(DEVICE)
        model.eval()
        return model

    def _load_ood_reference(self):
        return torch.load(OOD_REFERENCE_PATH, map_location=DEVICE, weights_only=True)

    def _load_quality_thresholds(self):
        with open(QUALITY_THRESHOLDS_PATH, "rb") as f:
            return pickle.load(f)

    def _load_temperature(self):
        with open(TEMPERATURE_PATH, "r") as f:
            return json.load(f)["temperature"]

    def _generate_gradcam_overlay(self, input_tensor, predicted_idx):
        """
        Génère l'image de superposition Grad-CAM (image + heatmap colorée),
        en uint8 RGB, prête à être sauvegardée en PNG/JPEG.

        Équivalent à show_gradcam() de l'original, mais colore la heatmap
        avec cv2.applyColorMap au lieu de plt.cm.jet (évite la dépendance
        matplotlib côté API — voir la docstring de app/ml/visualization.py).
        """
        heatmap, _ = self.gradcam.generate(input_tensor, target_class=predicted_idx)

        image_np = denormalize_image(input_tensor.squeeze(0))
        heatmap_resized = cv2.resize(heatmap, (image_np.shape[1], image_np.shape[0]))

        heatmap_uint8 = np.uint8(255 * heatmap_resized)
        heatmap_colored_bgr = cv2.applyColorMap(heatmap_uint8, cv2.COLORMAP_JET)
        heatmap_colored = cv2.cvtColor(heatmap_colored_bgr, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0

        overlay = np.clip(0.5 * image_np + 0.5 * heatmap_colored, 0, 1)
        return (overlay * 255).astype(np.uint8)

    def run(self, pil_image):
        """
        Exécute le pipeline complet sur une image PIL (mode RGB).

        Returns:
            dict — la clé "stage" indique où le pipeline s'est arrêté :
              - "quality_rejected" : image techniquement inexploitable
              - "ood_rejected"     : image jugée hors-sujet (pas un palmier)
              - "success"          : diagnostic complet, avec Grad-CAM
        """
        # ------------------------------------------------------------
        # 1. Contrôle qualité (sur l'image brute, avant preprocessing)
        # ------------------------------------------------------------
        quality_result = check_image_quality(pil_image, self.quality_thresholds)
        if quality_result["has_quality_issue"]:
            return {
                "stage": "quality_rejected",
                "quality_issues": quality_result["issues"],
                "quality_metrics": quality_result["metrics"],
            }

        # ------------------------------------------------------------
        # 2. Préprocessing (resize + normalisation ImageNet)
        # ------------------------------------------------------------
        input_tensor = self.transform(pil_image).unsqueeze(0).to(DEVICE)

        # ------------------------------------------------------------
        # 3. Détection hors-distribution (Mahalanobis + MSP)
        # ------------------------------------------------------------
        ood_result = detect_ood_combined(
            self.model,
            input_tensor.squeeze(0),
            self.ood_ref["centroids_reduced"],
            self.ood_ref["thresholds_reduced"],
            self.ood_ref["inv_covariance"],
            self.ood_ref["pca"],
            self.ood_ref["msp_threshold"],
            DEVICE,
            CLASS_NAMES,
        )
        if ood_result["is_ood"]:
            return {
                "stage": "ood_rejected",
                "quality_metrics": quality_result["metrics"],
                "ood_detail": ood_result,
            }

        # ------------------------------------------------------------
        # 4. Classification avec confiance calibrée (Temperature Scaling)
        # ------------------------------------------------------------
        with torch.no_grad():
            logits = self.model(input_tensor)
            probabilities = apply_temperature(logits, self.temperature).squeeze(0).cpu().numpy()

        predicted_idx = int(probabilities.argmax())
        predicted_class = CLASS_NAMES[predicted_idx]
        confidence = float(probabilities[predicted_idx])

        # ------------------------------------------------------------
        # 5. Grad-CAM (forward + backward séparés, nécessitent les gradients)
        # ------------------------------------------------------------
        gradcam_overlay = self._generate_gradcam_overlay(input_tensor, predicted_idx)

        return {
            "stage": "success",
            "quality_metrics": quality_result["metrics"],
            "ood_detail": ood_result,
            "predicted_class": predicted_class,
            "confidence": confidence,
            "probabilities": {
                CLASS_NAMES[i]: float(p) for i, p in enumerate(probabilities)
            },
            "gradcam_overlay": gradcam_overlay,  # numpy array uint8 RGB — à sauvegarder par l'appelant
        }


# ----------------------------------------------------------------------
# Singleton : une seule instance, créée au démarrage de l'API
# ----------------------------------------------------------------------
_inference_engine: "InferenceEngine | None" = None


def get_inference_engine() -> InferenceEngine:
    global _inference_engine
    if _inference_engine is None:
        _inference_engine = InferenceEngine()
    return _inference_engine