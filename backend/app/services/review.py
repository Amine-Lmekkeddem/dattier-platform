"""Vérification humaine : confirmer, corriger ou écarter une prédiction (avec traçabilité)."""
from sqlalchemy.orm import Session

from app.classes import CLASS_NAMES
from app.models import Admin, CorrectionLog, Prediction, utcnow
from app.services import dataset


def apply_review(db: Session, pred: Prediction, admin: Admin, action: str, label: str | None, comment: str | None):
    prev_status = pred.review_status
    prev_class = pred.corrected_class or pred.predicted_class

    if action == "discard":
        pred.review_status, pred.corrected_class = "discarded", None
        dataset.remove_sample(db, pred)
        log_action, new_class = "discard", None
    elif action == "validate":
        if label not in CLASS_NAMES:
            raise ValueError("Classe inconnue.")
        if pred.stage == "success" and pred.predicted_class == label:
            pred.review_status, pred.corrected_class = "confirmed", None
            source, log_action = "confirmed", "confirm"
        else:
            pred.review_status, pred.corrected_class = "corrected", label
            source, log_action = "corrected", "correct"
        dataset.upsert_sample(db, pred, label, admin.username, source)   # image + label validé -> dataset
        new_class = label
    else:
        raise ValueError("Action inconnue.")

    pred.reviewed_at, pred.reviewed_by = utcnow(), admin.username
    pred.review_comment = (comment or "").strip()[:1000] or None
    db.add(CorrectionLog(prediction_id=pred.id, admin_username=admin.username, action=log_action,
                         previous_status=prev_status, previous_class=prev_class, new_class=new_class,
                         comment=pred.review_comment))
    db.commit()
    return pred
