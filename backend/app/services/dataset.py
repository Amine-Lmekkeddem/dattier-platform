"""Dataset d'apprentissage : images corrigées/validées + compteur de "nouvelles images"."""
import shutil

from sqlalchemy import or_
from sqlalchemy.orm import Session

from app.config import COUNT_CONFIRMED, DATASET_DIR, HOLDOUT_FRACTION, STORAGE_DIR, abs_path
from app.models import Prediction, TrainingSample, utcnow


def is_holdout(prediction_id: str) -> bool:
    """Décision déterministe (par hash de l'id) : ~15 % des images validées ne servent
    jamais à entraîner, uniquement à comparer le candidat au modèle en production."""
    return int(prediction_id[:8], 16) % 100 < int(HOLDOUT_FRACTION * 100)


def counted_filter():
    f = [TrainingSample.cycle_id.is_(None)]            # "nouvelle" = pas encore utilisée par un cycle
    if not COUNT_CONFIRMED:
        f.append(TrainingSample.source == "corrected")
    return f


def new_samples_count(db: Session) -> int:
    return db.query(TrainingSample).filter(*counted_filter()).count()


def upsert_sample(db: Session, pred: Prediction, label: str, admin: str, source: str):
    rel = f"dataset/{label}/{pred.id}.jpg"
    dst = abs_path(rel)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(abs_path(pred.image_path), dst)
    s = db.query(TrainingSample).filter(TrainingSample.prediction_id == pred.id).first()
    if s:
        if s.image_path != rel:                          # re-labellisation : on déplace le fichier
            old = abs_path(s.image_path)
            if old.exists():
                old.unlink()
        s.image_path, s.label, s.source, s.validated_by = rel, label, source, admin
    else:
        db.add(TrainingSample(prediction_id=pred.id, image_path=rel, label=label, source=source,
                              validated_by=admin, is_holdout=is_holdout(pred.id)))


def remove_sample(db: Session, pred: Prediction):
    s = db.query(TrainingSample).filter(TrainingSample.prediction_id == pred.id).first()
    if s:
        f = abs_path(s.image_path)
        if f.exists():
            f.unlink()
        db.delete(s)
