# PalmierScan — plateforme de diagnostic avec apprentissage continu

Implémente le cahier des charges : interface publique sans compte, administration sécurisée, stockage permanent,
réentraînement automatique tous les 200 NOUVELLES images validées.

## Démarrage (local)
```bash
cd backend
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
cp ../.env.example ../.env        # puis éditer ADMIN_PASSWORD, BASE_TRAIN_DIR...
# copier best_model.pt, ood_reference.pt, quality_thresholds.pkl, temperature.json dans app/ml/artifacts/
set -a; source ../.env; set +a
uvicorn app.main:app --reload
```
- Public : http://localhost:8000/ — Admin : http://localhost:8000/admin/
- Autre admin : `python -m app.cli create-admin --username nom`
- Docker : `docker compose up --build`
- Tests (sans modèle) : `pytest backend/tests`

## Architecture
```
frontend/            HTML/JS/CSS purs (public + /admin)
backend/app/
  ml/                vos modules (inference, ood_detection, calibration, ...) + artifacts/ = modèle EN PRODUCTION
  routers/           public.py (/api/predict) · admin.py (/api/admin/*)
  services/          engine (modèle chargé 1 fois) · predictions · review (audit) · dataset · retraining · model_registry
  training/          pipeline.py + job.py (sous-processus de réentraînement)
storage/             platform.db, uploads/, gradcam/, dataset/<classe>/, model_versions/vN/, logs/
```

## Cycle d'apprentissage continu
1. L'admin valide (confirme/corrige) une prédiction → image + label copiés dans `dataset/<classe>/` (`cycle_id = NULL` = nouvelle).
2. À `RETRAIN_THRESHOLD` (200) nouvelles images → un sous-processus se lance (jamais deux en parallèle).
3. Dataset global = dataset d'origine + toutes les images validées (anciennes comprises). ~15 % des images validées
   (choisies par hash, toujours les mêmes) sont réservées à l'évaluation et ne servent jamais à entraîner.
4. Transfer learning depuis les poids en production (warm-up de la tête puis fine-tuning), puis recalibrage
   (température) et nouvelle référence OOD. Les seuils qualité sont conservés.
5. Candidat et production sont évalués sur le MÊME jeu. Déploiement seulement si accuracy ≥ `MIN_ACCURACY`
   et pas de régression (accuracy, F1 macro). Sinon : rejeté, production inchangée.
6. L'ancienne version reste dans `storage/model_versions/` ; retour arrière en un clic (onglet Modèles).
7. Après un cycle évalué (déployé OU rejeté) le compteur repart à 0. Après un ÉCHEC technique il n'est pas remis à zéro.

## Points d'attention
- **Montez le dataset d'origine** (`BASE_TRAIN_DIR`, `BASE_EVAL_DIR`) : sinon le modèle n'est réentraîné que sur ~200 images
  (risque d'oubli) et l'évaluation repose sur ~30 images seulement.
- Les 200 images n'ont pas de garantie d'équilibre entre classes : surveillez le recall par classe (affiché dans les cycles).
- Une seule instance de l'API (limiteurs et verrous en mémoire). Derrière un proxy : HTTPS obligatoire pour l'admin.
- Les images sont accessibles par leur URL (identifiant aléatoire de 128 bits), sans compte.
