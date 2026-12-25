"""Versions du modèle : le modèle en production vit dans app/ml/artifacts ;
chaque version (y compris l'ancienne, conservée en cas de régression) a son dossier model_versions/vN."""
import os
import shutil
from pathlib import Path

from sqlalchemy.orm import Session

from app.config import ARTIFACT_FILES, ARTIFACTS_DIR, MODEL_VERSIONS_DIR, STORAGE_DIR
from app.models import ModelVersion, utcnow


def _atomic_copy(src: Path, dst: Path):
    tmp = dst.with_name(dst.name + ".tmp")
    shutil.copy2(src, tmp)
    os.replace(tmp, dst)


def production(db: Session) -> ModelVersion | None:
    return db.query(ModelVersion).filter(ModelVersion.status == "production").first()


def production_name(db: Session) -> str:
    mv = production(db)
    return mv.name if mv else "v?"


def next_number(db: Session) -> int:
    last = db.query(ModelVersion).order_by(ModelVersion.number.desc()).first()
    return (last.number + 1) if last else 1


def ensure_initial_version(db: Session):
    """Au premier démarrage : enregistre le modèle fourni (artifacts/) comme v1."""
    if db.query(ModelVersion).count() > 0:
        return
    if not all((ARTIFACTS_DIR / f).exists() for f in ARTIFACT_FILES):
        return
    d = MODEL_VERSIONS_DIR / "v1"
    d.mkdir(parents=True, exist_ok=True)
    for f in ARTIFACT_FILES:
        shutil.copy2(ARTIFACTS_DIR / f, d / f)
    db.add(ModelVersion(number=1, name="v1", status="production", source="modèle initial",
                        path=str(d.relative_to(STORAGE_DIR)), activated_at=utcnow()))
    db.commit()


def activate(db: Session, mv: ModelVersion):
    """Copie les fichiers de la version vers artifacts/ et la marque en production.
    L'ancienne version reste intacte dans son dossier (archived) : retour arrière possible."""
    src = STORAGE_DIR / mv.path
    for f in ARTIFACT_FILES:
        _atomic_copy(src / f, ARTIFACTS_DIR / f)
    for other in db.query(ModelVersion).filter(ModelVersion.status == "production").all():
        other.status = "archived"
    mv.status = "production"
    mv.activated_at = utcnow()
    db.commit()
