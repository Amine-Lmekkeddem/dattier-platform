"""Configuration centralisée — tout se règle par variables d'environnement (voir .env.example)."""
import os
import secrets
from pathlib import Path


def _bool(name, default):
    return os.getenv(name, str(default)).strip().lower() in ("1", "true", "yes", "on")


def _opt_path(name):
    v = os.getenv(name, "").strip()
    return Path(v) if v else None


BASE_DIR = Path(__file__).resolve().parent.parent          # backend/
PROJECT_DIR = BASE_DIR.parent
FRONTEND_DIR = Path(os.getenv("FRONTEND_DIR", PROJECT_DIR / "frontend"))

# --- Stockage (tout ce qui est écrit par l'application) --------------------
STORAGE_DIR = Path(os.getenv("STORAGE_DIR", PROJECT_DIR / "storage")).resolve()
UPLOADS_DIR = STORAGE_DIR / "uploads"          # images soumises (toutes, définitivement)
GRADCAM_DIR = STORAGE_DIR / "gradcam"
DATASET_DIR = STORAGE_DIR / "dataset"          # images corrigées/validées : dataset/<classe>/<id>.jpg
MODEL_VERSIONS_DIR = STORAGE_DIR / "model_versions"
LOGS_DIR = STORAGE_DIR / "logs"
ARTIFACTS_DIR = BASE_DIR / "app" / "ml" / "artifacts"   # modèle EN PRODUCTION (lu par inference.py)
ARTIFACT_FILES = ["best_model.pt", "ood_reference.pt", "quality_thresholds.pkl", "temperature.json"]

for _d in (STORAGE_DIR, UPLOADS_DIR, GRADCAM_DIR, DATASET_DIR, MODEL_VERSIONS_DIR, LOGS_DIR, ARTIFACTS_DIR):
    _d.mkdir(parents=True, exist_ok=True)

DATABASE_URL = os.getenv("DATABASE_URL", f"sqlite:///{STORAGE_DIR / 'platform.db'}")


def _load_secret():
    env = os.getenv("SECRET_KEY", "").strip()
    if env:
        return env
    f = STORAGE_DIR / ".secret_key"          # généré une fois, réutilisé aux redémarrages
    if f.exists():
        return f.read_text().strip()
    key = secrets.token_hex(32)
    f.write_text(key)
    return key


SECRET_KEY = _load_secret()
ACCESS_TOKEN_MINUTES = int(os.getenv("ACCESS_TOKEN_MINUTES", "480"))
ADMIN_USERNAME = os.getenv("ADMIN_USERNAME", "").strip()
ADMIN_PASSWORD = os.getenv("ADMIN_PASSWORD", "")

# --- Interface publique ------------------------------------------------------
MAX_FILES_PER_REQUEST = int(os.getenv("MAX_FILES_PER_REQUEST", "10"))
MAX_FILE_MB = int(os.getenv("MAX_FILE_MB", "10"))
RATE_LIMIT_IMAGES_PER_MIN = int(os.getenv("RATE_LIMIT_IMAGES_PER_MIN", "40"))
UNCERTAIN_CONFIDENCE = float(os.getenv("UNCERTAIN_CONFIDENCE", "0.70"))   # en dessous : "à vérifier"

# --- Apprentissage continu ---------------------------------------------------
AUTO_RETRAIN = _bool("AUTO_RETRAIN", True)
RETRAIN_THRESHOLD = int(os.getenv("RETRAIN_THRESHOLD", "200"))        # nouvelles images validées
COUNT_CONFIRMED = _bool("COUNT_CONFIRMED_IN_TRAINING", True)           # une prédiction confirmée compte-t-elle ?
HOLDOUT_FRACTION = float(os.getenv("HOLDOUT_FRACTION", "0.15"))        # part des nouvelles images réservée à l'évaluation
MIN_EVAL_SAMPLES = int(os.getenv("MIN_EVAL_SAMPLES", "20"))

BASE_TRAIN_DIR = _opt_path("BASE_TRAIN_DIR")   # dataset d'origine, sous-dossiers par classe (FORTEMENT recommandé)
BASE_EVAL_DIR = _opt_path("BASE_EVAL_DIR")     # jeu de test d'origine (optionnel mais recommandé)

EPOCHS_WARMUP = int(os.getenv("EPOCHS_WARMUP", "3"))
EPOCHS_FINETUNE = int(os.getenv("EPOCHS_FINETUNE", "7"))
BATCH_SIZE = int(os.getenv("BATCH_SIZE", "32"))
LR_HEAD = float(os.getenv("LR_HEAD", "1e-3"))
LR_FINETUNE = float(os.getenv("LR_FINETUNE", "1e-4"))

# Critères de déploiement du candidat
MIN_ACCURACY = float(os.getenv("MIN_ACCURACY", "0.85"))
ACCURACY_TOLERANCE = float(os.getenv("ACCURACY_TOLERANCE", "0.005"))
F1_TOLERANCE = float(os.getenv("F1_TOLERANCE", "0.01"))


def abs_path(rel):
    """Chemin relatif au stockage -> chemin absolu."""
    return STORAGE_DIR / rel
