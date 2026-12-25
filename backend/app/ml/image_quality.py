# Étape 1 : Détection du flou (netteté)

"""
image_quality.py — Détection de problèmes de qualité technique d'image
(flou, sur/sous-exposition) pour Dattier Disease Detection.

Ces vérifications sont indépendantes de la détection hors-distribution
(ood_detection.py) : une image peut être un vrai palmier tout en étant
techniquement inexploitable (floue, mal éclairée).
"""

import numpy as np
import cv2
from pathlib import Path
from PIL import Image


def compute_sharpness(pil_image):
    """
    Calcule la netteté d'une image via la variance du Laplacien,
    après égalisation d'histogramme pour rendre la mesure indépendante
    de la luminosité globale de l'image (une image sombre mais nette
    ne doit pas être confondue avec une image floue).
    """
    gray = np.array(pil_image.convert("L"))
    gray_equalized = cv2.equalizeHist(gray)  # normalise le contraste

    laplacian = cv2.Laplacian(gray_equalized, cv2.CV_64F)
    return laplacian.var()


def compute_exposure_metrics(pil_image):
    """
    Calcule des métriques d'exposition : luminosité moyenne et proportion
    de pixels saturés (trop sombres ou trop clairs).

    Args:
        pil_image : image PIL (mode RGB)

    Returns:
        dict avec :
            mean_brightness (float) : luminosité moyenne (0-255)
            pct_dark_pixels (float) : proportion de pixels quasi-noirs (<10)
            pct_bright_pixels (float) : proportion de pixels quasi-cramés (>245)
    """
    gray = np.array(pil_image.convert("L")).astype(np.float32)

    mean_brightness = gray.mean()
    pct_dark_pixels = (gray < 10).sum() / gray.size
    pct_bright_pixels = (gray > 245).sum() / gray.size

    return {
        "mean_brightness": mean_brightness,
        "pct_dark_pixels": pct_dark_pixels,
        "pct_bright_pixels": pct_bright_pixels,
    }


def compute_quality_thresholds(image_dir, sharpness_percentile=5,
                                  brightness_percentiles=(1, 99),
                                  saturation_percentile=95):
    """
    Calibre les seuils de qualité (netteté, exposition) à partir de toutes
    les images d'un dossier (typiquement data/splits/train/, structuré
    en sous-dossiers par classe).

    Returns:
        dict contenant tous les seuils calibrés
    """
    image_dir = Path(image_dir)
    sharpness_values = []
    brightness_values = []
    dark_pct_values = []
    bright_pct_values = []

    image_paths = [p for p in image_dir.rglob("*") if p.is_file()]

    for path in image_paths:
        try:
            img = Image.open(path).convert("RGB")
        except Exception:
            continue  # ignore les fichiers non lisibles comme image

        sharpness_values.append(compute_sharpness(img))
        exposure = compute_exposure_metrics(img)
        brightness_values.append(exposure["mean_brightness"])
        dark_pct_values.append(exposure["pct_dark_pixels"])
        bright_pct_values.append(exposure["pct_bright_pixels"])

    sharpness_values = np.array(sharpness_values)
    brightness_values = np.array(brightness_values)
    dark_pct_values = np.array(dark_pct_values)
    bright_pct_values = np.array(bright_pct_values)

    thresholds = {
        "min_sharpness": np.percentile(sharpness_values, sharpness_percentile),
        "min_brightness": np.percentile(brightness_values, brightness_percentiles[0]),
        "max_brightness": np.percentile(brightness_values, brightness_percentiles[1]),
        "max_pct_dark_pixels": np.percentile(dark_pct_values, saturation_percentile),
        "max_pct_bright_pixels": np.percentile(bright_pct_values, saturation_percentile),
    }

    return thresholds, {
        "sharpness": sharpness_values,
        "brightness": brightness_values,
        "dark_pct": dark_pct_values,
        "bright_pct": bright_pct_values,
    }


def check_image_quality(pil_image, thresholds):
    """
    Vérifie la qualité technique d'une image brute (avant preprocessing),
    et retourne un diagnostic détaillé.

    Args:
        pil_image : image PIL brute (mode RGB), AVANT resize/normalize
        thresholds : dict retourné par compute_quality_thresholds

    Returns:
        dict avec :
            has_quality_issue (bool) : True si au moins un problème détecté
            issues (list[str]) : liste des problèmes détectés, en langage clair
            metrics (dict) : valeurs brutes mesurées, pour diagnostic technique
    """
    sharpness = compute_sharpness(pil_image)
    exposure = compute_exposure_metrics(pil_image)

    issues = []

    if sharpness < thresholds["min_sharpness"]:
        issues.append("Image floue — la photo manque de netteté.")

    if exposure["mean_brightness"] < thresholds["min_brightness"]:
        issues.append("Image trop sombre — reprenez la photo avec plus de lumière.")

    if exposure["mean_brightness"] > thresholds["max_brightness"]:
        issues.append("Image surexposée — évitez le plein soleil direct sur le sujet.")

    if exposure["pct_dark_pixels"] > thresholds["max_pct_dark_pixels"]:
        issues.append("Zones d'ombre importantes détectées sur l'image.")

    if exposure["pct_bright_pixels"] > thresholds["max_pct_bright_pixels"]:
        issues.append("Zones de surexposition (reflets/éblouissement) détectées.")

    return {
        "has_quality_issue": len(issues) > 0,
        "issues": issues,
        "metrics": {
            "sharpness": sharpness,
            "mean_brightness": exposure["mean_brightness"],
            "pct_dark_pixels": exposure["pct_dark_pixels"],
            "pct_bright_pixels": exposure["pct_bright_pixels"],
        },
    }
