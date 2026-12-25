from datetime import datetime, timedelta, timezone

from fastapi import APIRouter, Depends, HTTPException, Request
from pydantic import BaseModel, Field
from sqlalchemy import func, or_
from sqlalchemy.orm import Session

from app import classes
from app.config import AUTO_RETRAIN, RETRAIN_THRESHOLD, UNCERTAIN_CONFIDENCE
from app.database import get_db
from app.deps import current_admin
from app.models import Admin, ModelVersion, Prediction, TrainingCycle, TrainingSample
from app.security import SlidingWindow, create_token, verify_password
from app.services import dataset, engine, model_registry, predictions, retraining, review

router = APIRouter()
_login_fails = SlidingWindow(8, 15 * 60)       # 8 échecs / 15 min / (IP, identifiant)


class LoginIn(BaseModel):
    username: str
    password: str


class ReviewIn(BaseModel):
    action: str = Field("validate", pattern="^(validate|discard)$")
    label: str | None = None
    comment: str | None = None


@router.post("/login")
def login(body: LoginIn, request: Request, db: Session = Depends(get_db)):
    key = f"{request.client.host if request.client else '?'}|{body.username.lower()}"
    if _login_fails.blocked(key):
        raise HTTPException(429, "Trop de tentatives. Réessayez dans quelques minutes.")
    admin = db.query(Admin).filter(Admin.username == body.username).first()
    if not admin or not verify_password(body.password, admin.password_hash):
        _login_fails.add(key)
        raise HTTPException(401, "Identifiant ou mot de passe incorrect.")
    _login_fails.reset(key)
    return {"token": create_token(admin.username), "username": admin.username}


@router.get("/me")
def me(admin: Admin = Depends(current_admin)):
    return {"username": admin.username}


# ------------------------------------------------------------------ tableau de bord
def _cycle_dict(c: TrainingCycle):
    return {"id": c.id, "status": c.status, "trigger": c.trigger, "started_at": c.started_at.isoformat() + "Z",
            "finished_at": c.finished_at.isoformat() + "Z" if c.finished_at else None, "n_new_samples": c.n_new_samples,
            "production_metrics": c.production_metrics, "candidate_metrics": c.candidate_metrics,
            "deployed": c.deployed, "model_version": c.model_version, "message": c.message}


def _version_dict(m: ModelVersion):
    return {"id": m.id, "name": m.name, "status": m.status, "source": m.source, "metrics": m.metrics,
            "created_at": m.created_at.isoformat() + "Z",
            "activated_at": m.activated_at.isoformat() + "Z" if m.activated_at else None}


@router.get("/stats")
def stats(db: Session = Depends(get_db), _: Admin = Depends(current_admin)):
    P = Prediction
    by_status = dict(db.query(P.review_status, func.count()).group_by(P.review_status).all())
    by_stage = dict(db.query(P.stage, func.count()).group_by(P.stage).all())
    by_class = dict(db.query(P.predicted_class, func.count()).filter(P.stage == "success").group_by(P.predicted_class).all())
    since = datetime.now(timezone.utc).replace(tzinfo=None) - timedelta(days=13)
    per_day = dict(db.query(func.date(P.created_at), func.count()).filter(P.created_at >= since)
                   .group_by(func.date(P.created_at)).all())
    days = [(since + timedelta(days=i)).strftime("%Y-%m-%d") for i in range(14)]
    prod = model_registry.production(db)
    last = db.query(TrainingCycle).order_by(TrainingCycle.id.desc()).first()
    return {
        "total": sum(by_status.values()),
        "by_class": [{"name": n, "label": classes.label_fr(n), "count": by_class.get(n, 0)} for n in classes.CLASS_NAMES],
        "rejected": {"quality": by_stage.get("quality_rejected", 0), "ood": by_stage.get("ood_rejected", 0)},
        "review": {k: by_status.get(k, 0) for k in ("pending", "confirmed", "corrected", "discarded")},
        "to_check": db.query(P).filter(P.review_status == "pending",
                                       or_(P.stage != "success", P.confidence < UNCERTAIN_CONFIDENCE)).count(),
        "new_images": dataset.new_samples_count(db), "threshold": RETRAIN_THRESHOLD,
        "training_total": db.query(TrainingSample).count(),
        "per_day": [{"day": d, "count": per_day.get(d, 0)} for d in days],
        "model": _version_dict(prod) if prod else None, "engine": engine.status(),
        "last_cycle": _cycle_dict(last) if last else None,
        "training_running": retraining.running_cycle(db) is not None,
    }


# ------------------------------------------------------------------ prédictions
@router.get("/predictions")
def list_predictions(page: int = 1, page_size: int = 25, status: str | None = None, stage: str | None = None,
                     predicted_class: str | None = None, q: str | None = None, uncertain: bool = False,
                     date_from: str | None = None, date_to: str | None = None, sort: str = "date_desc",
                     db: Session = Depends(get_db), _: Admin = Depends(current_admin)):
    P = Prediction
    query = db.query(P)
    if status:
        query = query.filter(P.review_status == status)
    if stage:
        query = query.filter(P.stage == stage)
    if predicted_class:
        query = query.filter(P.predicted_class == predicted_class)
    if uncertain:
        query = query.filter(or_(P.stage != "success", P.confidence < UNCERTAIN_CONFIDENCE))
    if q:
        like = f"%{q.strip()}%"
        query = query.filter(or_(P.id.ilike(like), P.original_filename.ilike(like)))
    try:
        if date_from:
            query = query.filter(P.created_at >= datetime.strptime(date_from, "%Y-%m-%d"))
        if date_to:
            query = query.filter(P.created_at < datetime.strptime(date_to, "%Y-%m-%d") + timedelta(days=1))
    except ValueError:
        raise HTTPException(400, "Date invalide (format AAAA-MM-JJ).")
    total = query.count()
    order = {"date_asc": P.created_at.asc(), "confidence_asc": P.confidence.asc(), "confidence_desc": P.confidence.desc()}
    query = query.order_by(order.get(sort, P.created_at.desc()))
    page_size = max(1, min(page_size, 100))
    items = query.offset((max(page, 1) - 1) * page_size).limit(page_size).all()
    return {"total": total, "page": page, "page_size": page_size,
            "items": [predictions.serialize_admin(p) for p in items]}


def _get_pred(db, pid):
    p = db.get(Prediction, pid)
    if not p:
        raise HTTPException(404, "Prédiction introuvable.")
    return p


@router.get("/predictions/{pid}")
def get_prediction(pid: str, db: Session = Depends(get_db), _: Admin = Depends(current_admin)):
    return predictions.serialize_admin(_get_pred(db, pid), with_logs=True)


@router.post("/predictions/{pid}/review")
def review_prediction(pid: str, body: ReviewIn, db: Session = Depends(get_db), admin: Admin = Depends(current_admin)):
    pred = _get_pred(db, pid)
    try:
        review.apply_review(db, pred, admin, body.action, body.label, body.comment)
    except ValueError as e:
        raise HTTPException(400, str(e))
    cycle_id = retraining.maybe_trigger(db)       # 200 nouvelles images validées atteintes ?
    return {"prediction": predictions.serialize_admin(pred, with_logs=True),
            "new_images": dataset.new_samples_count(db), "threshold": RETRAIN_THRESHOLD, "retraining_started": cycle_id}


# ------------------------------------------------------------------ apprentissage continu & modèles
@router.get("/training")
def training_status(db: Session = Depends(get_db), _: Admin = Depends(current_admin)):
    cycles = db.query(TrainingCycle).order_by(TrainingCycle.id.desc()).limit(15).all()
    return {"new_images": dataset.new_samples_count(db), "threshold": RETRAIN_THRESHOLD, "auto": AUTO_RETRAIN,
            "running": retraining.running_cycle(db) is not None, "cycles": [_cycle_dict(c) for c in cycles]}


@router.post("/training/trigger")
def trigger(db: Session = Depends(get_db), _: Admin = Depends(current_admin)):
    cid = retraining.maybe_trigger(db, manual=True)
    if not cid:
        raise HTTPException(409, f"Impossible : cycle déjà en cours ou moins de {RETRAIN_THRESHOLD} nouvelles images validées.")
    return {"cycle_id": cid}


@router.get("/models")
def models(db: Session = Depends(get_db), _: Admin = Depends(current_admin)):
    return [_version_dict(m) for m in db.query(ModelVersion).order_by(ModelVersion.number.desc()).all()]


@router.post("/models/{mid}/activate")
def activate_model(mid: int, db: Session = Depends(get_db), _: Admin = Depends(current_admin)):
    """Retour arrière manuel vers une version conservée."""
    mv = db.get(ModelVersion, mid)
    if not mv or mv.status == "rejected":
        raise HTTPException(404, "Version introuvable ou rejetée.")
    if retraining.running_cycle(db):
        raise HTTPException(409, "Un réentraînement est en cours.")
    model_registry.activate(db, mv)
    engine.reload_engine()
    return _version_dict(mv)
