"""Déclenchement du réentraînement automatique (seuil de nouvelles images validées).

Le travail lourd tourne dans un SOUS-PROCESSUS (python -m app.training.job <id>) :
un plantage ou un manque de mémoire ne peut pas faire tomber l'API, et l'entraînement
ne bloque pas les prédictions.
"""
import logging
import subprocess
import sys
import threading

from sqlalchemy.orm import Session

from app.config import AUTO_RETRAIN, BASE_DIR, LOGS_DIR, RETRAIN_THRESHOLD
from app.database import SessionLocal
from app.models import TrainingCycle, utcnow
from app.services import dataset, engine

logger = logging.getLogger("retraining")
_lock = threading.Lock()


def running_cycle(db: Session):
    return db.query(TrainingCycle).filter(TrainingCycle.status == "running").first()


def mark_interrupted(db: Session):
    for c in db.query(TrainingCycle).filter(TrainingCycle.status == "running").all():
        c.status, c.finished_at = "failed", utcnow()
        c.message = "Interrompu (redémarrage du serveur). Les images restent en attente : un nouveau cycle sera relancé."
    db.commit()


def maybe_trigger(db: Session, manual: bool = False):
    """Lance un cycle si 200 NOUVELLES images validées sont disponibles. Retourne l'id du cycle ou None."""
    if not AUTO_RETRAIN and not manual:
        return None
    with _lock:
        if running_cycle(db):
            return None
        if not manual:        # anti-boucle : après un échec, on attend 1 h avant de retenter automatiquement
            last = db.query(TrainingCycle).order_by(TrainingCycle.id.desc()).first()
            if last and last.status == "failed" and last.finished_at and (utcnow() - last.finished_at).total_seconds() < 3600:
                return None
        n = dataset.new_samples_count(db)
        if n < RETRAIN_THRESHOLD:
            return None
        cycle = TrainingCycle(status="running", trigger="manual" if manual else "auto", n_new_samples=n,
                              message="Cycle démarré.")
        db.add(cycle)
        db.commit()
        threading.Thread(target=_run_job, args=(cycle.id,), daemon=True, name=f"retrain-{cycle.id}").start()
        return cycle.id


def _run_job(cycle_id: int):
    log = LOGS_DIR / f"cycle_{cycle_id}.log"
    try:
        with open(log, "w") as fh:
            code = subprocess.run([sys.executable, "-m", "app.training.job", str(cycle_id)],
                                  cwd=BASE_DIR, stdout=fh, stderr=subprocess.STDOUT).returncode
    except Exception as e:          # impossible de lancer le sous-processus
        code = -1
        logger.exception("Lancement du job impossible : %s", e)

    db = SessionLocal()
    try:
        cycle = db.get(TrainingCycle, cycle_id)
        if cycle and cycle.status == "running":      # le job n'a pas pu conclure lui-même
            cycle.status, cycle.finished_at = "failed", utcnow()
            cycle.message = f"Le job s'est arrêté de façon inattendue (code {code}). Voir storage/logs/cycle_{cycle_id}.log"
            db.commit()
        if cycle and cycle.deployed:
            engine.reload_engine()                   # le nouveau modèle sert immédiatement
    finally:
        db.close()
