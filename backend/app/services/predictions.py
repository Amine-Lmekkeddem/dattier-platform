import io
import logging
import uuid

import numpy as np
from PIL import Image, ImageOps

from app import classes
from app.config import GRADCAM_DIR, STORAGE_DIR, UNCERTAIN_CONFIDENCE, UPLOADS_DIR
from app.models import Prediction
from app.services import engine, model_registry

logger = logging.getLogger("predictions")
Image.MAX_IMAGE_PIXELS = 50_000_000


class InvalidImage(ValueError):
    pass


def to_jsonable(o):
    """Les métriques du pipeline contiennent des types numpy : on les convertit pour JSON/SQL."""
    if isinstance(o, dict):
        return {str(k): to_jsonable(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [to_jsonable(v) for v in o]
    if isinstance(o, np.generic):
        return o.item()
    if isinstance(o, np.ndarray):
        return o.tolist()
    return o


def open_image(data: bytes) -> Image.Image:
    try:
        img = Image.open(io.BytesIO(data))
        img.load()
    except Exception:
        raise InvalidImage("Fichier illisible : ce n'est pas une image valide (JPEG, PNG, WebP…).")
    img = ImageOps.exif_transpose(img)        # orientation des photos de smartphone
    return img.convert("RGB")


def create_prediction(db, data: bytes, filename: str) -> Prediction:
    img = open_image(data)
    pid = uuid.uuid4().hex
    img_rel = f"uploads/{pid}.jpg"
    img.save(UPLOADS_DIR / f"{pid}.jpg", "JPEG", quality=92)        # TOUTES les images sont conservées

    result = engine.run(img)                                          # qualité -> OOD -> prédiction -> calibration
    stage = result["stage"]

    pred = Prediction(
        id=pid, original_filename=(filename or "image")[:255], image_path=img_rel, stage=stage,
        model_version=model_registry.production_name(db),
        quality_metrics=to_jsonable(result.get("quality_metrics")),
        has_quality_issue=stage == "quality_rejected",
        quality_issues=to_jsonable(result.get("quality_issues", [])),
        is_ood=stage == "ood_rejected",
        ood_detail=to_jsonable(result.get("ood_detail")),
    )
    if stage == "success":
        pred.predicted_class = result["predicted_class"]
        pred.confidence = float(result["confidence"])
        pred.probabilities = to_jsonable(result["probabilities"])
        Image.fromarray(result["gradcam_overlay"]).save(GRADCAM_DIR / f"{pid}.jpg", "JPEG", quality=88)
        pred.gradcam_path = f"gradcam/{pid}.jpg"
    db.add(pred)
    db.commit()
    return pred


# ---------------------------------------------------------------- sérialisation
def _url(rel):
    return f"/media/{rel}" if rel else None


def _iso(dt):
    return dt.isoformat() + "Z" if dt else None


def serialize_public(p: Prediction) -> dict:
    warnings, message = [], None
    if p.stage == "quality_rejected":
        message = "La qualité de la photo ne permet pas un diagnostic fiable."
        warnings = list(p.quality_issues or [])
    elif p.stage == "ood_rejected":
        message = ("Cette image ne semble pas correspondre à une feuille ou une palme de palmier dattier. "
                   "Reprenez la photo en cadrant la zone à examiner.")
    elif p.confidence is not None and p.confidence < UNCERTAIN_CONFIDENCE:
        warnings.append("Confiance modérée : ce résultat sera vérifié par un expert.")
    top = sorted((p.probabilities or {}).items(), key=lambda kv: -kv[1])[:3]
    return {
        "id": p.id, "created_at": _iso(p.created_at), "filename": p.original_filename,
        "stage": p.stage, "image_url": _url(p.image_path), "gradcam_url": _url(p.gradcam_path),
        "predicted_class": p.predicted_class, "label": classes.label_fr(p.predicted_class),
        "confidence": p.confidence,
        "top3": [{"class": k, "label": classes.label_fr(k), "probability": v} for k, v in top],
        "quality_alert": p.stage == "quality_rejected", "ood_alert": p.stage == "ood_rejected",
        "warnings": warnings, "message": message,
    }


def serialize_admin(p: Prediction, with_logs=False) -> dict:
    d = serialize_public(p)
    ood = p.ood_detail or {}
    d.update({
        "model_version": p.model_version, "probabilities": p.probabilities,
        "quality_issues": p.quality_issues, "quality_metrics": p.quality_metrics, "ood_detail": p.ood_detail,
        "model_guess": ood.get("predicted_class"), "model_guess_confidence": ood.get("confidence"),
        "review_status": p.review_status, "corrected_class": p.corrected_class,
        "corrected_label": classes.label_fr(p.corrected_class),
        "final_class": p.corrected_class or p.predicted_class,
        "reviewed_at": _iso(p.reviewed_at), "reviewed_by": p.reviewed_by, "review_comment": p.review_comment,
        "uncertain": p.stage != "success" or (p.confidence or 0) < UNCERTAIN_CONFIDENCE,
    })
    if with_logs:
        d["logs"] = [{
            "id": l.id, "admin": l.admin_username, "action": l.action, "previous_status": l.previous_status,
            "previous_class": l.previous_class, "new_class": l.new_class, "comment": l.comment,
            "created_at": _iso(l.created_at),
        } for l in p.logs]
    return d
