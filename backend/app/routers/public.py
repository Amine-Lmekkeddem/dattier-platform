from fastapi import APIRouter, Depends, File, HTTPException, Request, UploadFile
from sqlalchemy.orm import Session

from app import classes
from app.config import MAX_FILE_MB, MAX_FILES_PER_REQUEST, RATE_LIMIT_IMAGES_PER_MIN
from app.database import get_db
from app.security import SlidingWindow
from app.services import engine, predictions

router = APIRouter()
_limiter = SlidingWindow(RATE_LIMIT_IMAGES_PER_MIN, 60)


@router.get("/health")
def health():
    return {"status": "ok", "model": engine.status()}


@router.get("/classes")
def get_classes():
    return [{"name": n, "label": classes.label_fr(n)} for n in classes.CLASS_NAMES]


@router.post("/predict")
def predict(request: Request, files: list[UploadFile] = File(...), db: Session = Depends(get_db)):
    """Accès libre, sans compte. Chaque image est analysée ET conservée côté serveur."""
    if not files:
        raise HTTPException(400, "Aucune image reçue.")
    if len(files) > MAX_FILES_PER_REQUEST:
        raise HTTPException(413, f"Maximum {MAX_FILES_PER_REQUEST} images par envoi.")
    ip = request.client.host if request.client else "?"
    if not _limiter.allow(ip, len(files)):
        raise HTTPException(429, "Trop d'images envoyées en peu de temps. Réessayez dans une minute.")

    results, errors = [], []
    for f in files:
        data = f.file.read(MAX_FILE_MB * 1024 * 1024 + 1)
        if len(data) > MAX_FILE_MB * 1024 * 1024:
            errors.append({"filename": f.filename, "error": f"Fichier trop lourd (max {MAX_FILE_MB} Mo)."})
            continue
        try:
            results.append(predictions.serialize_public(predictions.create_prediction(db, data, f.filename)))
        except predictions.InvalidImage as e:
            errors.append({"filename": f.filename, "error": str(e)})
        except engine.EngineUnavailable:
            raise HTTPException(503, "Le modèle n'est pas disponible pour le moment. Réessayez plus tard.")
    return {"results": results, "errors": errors}
