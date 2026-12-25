from datetime import datetime, timezone

from sqlalchemy import JSON, Boolean, DateTime, Float, ForeignKey, Index, Integer, String, Text
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.database import Base


def utcnow():
    return datetime.now(timezone.utc).replace(tzinfo=None)   # UTC naïf, sérialisé avec "Z"


class Admin(Base):
    __tablename__ = "admins"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, index=True)
    password_hash: Mapped[str] = mapped_column(String(255))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)


class Prediction(Base):
    """Une image soumise + tout ce que le pipeline en a dit (section 4 du cahier des charges)."""
    __tablename__ = "predictions"
    id: Mapped[str] = mapped_column(String(32), primary_key=True)                 # identifiant unique
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow, index=True)  # date/heure de soumission
    original_filename: Mapped[str] = mapped_column(String(255), default="")
    image_path: Mapped[str] = mapped_column(String(255))                          # relatif à STORAGE_DIR
    gradcam_path: Mapped[str | None] = mapped_column(String(255), nullable=True)

    stage: Mapped[str] = mapped_column(String(24), index=True)    # success | quality_rejected | ood_rejected
    predicted_class: Mapped[str | None] = mapped_column(String(64), nullable=True, index=True)
    confidence: Mapped[float | None] = mapped_column(Float, nullable=True)        # confiance calibrée
    probabilities: Mapped[dict | None] = mapped_column(JSON, nullable=True)

    has_quality_issue: Mapped[bool] = mapped_column(Boolean, default=False)       # contrôles qualité
    quality_issues: Mapped[list] = mapped_column(JSON, default=list)
    quality_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    is_ood: Mapped[bool] = mapped_column(Boolean, default=False)                  # détection OOD
    ood_detail: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    model_version: Mapped[str] = mapped_column(String(32), default="")

    # vérification humaine : pending | confirmed | corrected | discarded
    review_status: Mapped[str] = mapped_column(String(16), default="pending", index=True)
    corrected_class: Mapped[str | None] = mapped_column(String(64), nullable=True)
    reviewed_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    reviewed_by: Mapped[str | None] = mapped_column(String(64), nullable=True)
    review_comment: Mapped[str | None] = mapped_column(Text, nullable=True)

    logs: Mapped[list["CorrectionLog"]] = relationship(back_populates="prediction", order_by="CorrectionLog.id")


class CorrectionLog(Base):
    """Journal d'audit : chaque décision de l'administrateur est conservée."""
    __tablename__ = "correction_logs"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prediction_id: Mapped[str] = mapped_column(ForeignKey("predictions.id"), index=True)
    admin_username: Mapped[str] = mapped_column(String(64))
    action: Mapped[str] = mapped_column(String(16))          # confirm | correct | discard
    previous_status: Mapped[str] = mapped_column(String(16))
    previous_class: Mapped[str | None] = mapped_column(String(64), nullable=True)
    new_class: Mapped[str | None] = mapped_column(String(64), nullable=True)
    comment: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    prediction: Mapped[Prediction] = relationship(back_populates="logs")


class TrainingCycle(Base):
    __tablename__ = "training_cycles"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    started_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    finished_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)
    status: Mapped[str] = mapped_column(String(16), default="running")   # running | deployed | rejected | failed
    trigger: Mapped[str] = mapped_column(String(16), default="auto")
    n_new_samples: Mapped[int] = mapped_column(Integer, default=0)
    production_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    candidate_metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    deployed: Mapped[bool] = mapped_column(Boolean, default=False)
    model_version: Mapped[str | None] = mapped_column(String(32), nullable=True)
    message: Mapped[str] = mapped_column(Text, default="")


class TrainingSample(Base):
    """Dataset d'apprentissage : image + label validé par un administrateur."""
    __tablename__ = "training_samples"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    prediction_id: Mapped[str] = mapped_column(ForeignKey("predictions.id"), unique=True)
    image_path: Mapped[str] = mapped_column(String(255))                 # dataset/<classe>/<id>.jpg
    label: Mapped[str] = mapped_column(String(64), index=True)
    source: Mapped[str] = mapped_column(String(16))                       # confirmed | corrected
    validated_by: Mapped[str] = mapped_column(String(64))
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    is_holdout: Mapped[bool] = mapped_column(Boolean, default=False)     # réservée à l'évaluation, jamais entraînée
    cycle_id: Mapped[int | None] = mapped_column(ForeignKey("training_cycles.id"), nullable=True, index=True)
    # cycle_id NULL = "nouvelle image" (compte pour le prochain seuil de 200)


class ModelVersion(Base):
    __tablename__ = "model_versions"
    id: Mapped[int] = mapped_column(Integer, primary_key=True)
    number: Mapped[int] = mapped_column(Integer, unique=True)
    name: Mapped[str] = mapped_column(String(32))                         # v1, v2, ...
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utcnow)
    status: Mapped[str] = mapped_column(String(16))                       # production | archived | rejected
    source: Mapped[str] = mapped_column(String(64), default="")
    path: Mapped[str] = mapped_column(String(255))                        # relatif à STORAGE_DIR
    metrics: Mapped[dict | None] = mapped_column(JSON, nullable=True)
    activated_at: Mapped[datetime | None] = mapped_column(DateTime, nullable=True)


Index("ix_pred_review_created", Prediction.review_status, Prediction.created_at)
