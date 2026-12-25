"""Pipeline de réentraînement (section 5.3 du cahier des charges).

1 seuil  2 nouvelles images  3 prétraitement  4 intégration au dataset global
5 transfer learning  6 évaluation vs production  7 déploiement conditionnel
8 conservation de l'ancien modèle  9 remise à zéro du compteur
"""
import json
import logging
import shutil

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader

from app import config as C
from app.classes import CLASS_NAMES
from app.database import SessionLocal
from app.ml.calibration import fit_temperature
from app.ml.ood_detection import (apply_pca, compute_class_centroids, compute_distance_threshold,
                                  compute_msp_threshold, compute_shared_covariance, fit_pca)
from app.ml.preprocessing import get_train_transform, get_val_test_transform
from app.ml.transfer_learning import create_model, freeze_backbone
from app.models import ModelVersion, TrainingCycle, TrainingSample, utcnow
from app.services import dataset, model_registry
from app.training.datasets import ListDataset, scan_folder

log = logging.getLogger("pipeline")
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
NC = len(CLASS_NAMES)


# ------------------------------------------------------------------ évaluation
@torch.no_grad()
def evaluate(model, samples):
    loader = DataLoader(ListDataset(samples, get_val_test_transform()), batch_size=C.BATCH_SIZE)
    model.eval().to(DEVICE)
    preds, labels = [], []
    for x, y in loader:
        preds.append(model(x.to(DEVICE)).argmax(1).cpu())
        labels.append(y)
    p, y = torch.cat(preds).numpy(), torch.cat(labels).numpy()
    f1s, recalls = [], {}
    for c in range(NC):
        tp = int(((p == c) & (y == c)).sum()); fp = int(((p == c) & (y != c)).sum()); fn = int(((p != c) & (y == c)).sum())
        if tp + fn:
            recalls[CLASS_NAMES[c]] = round(tp / (tp + fn), 4)
        if tp + fn + fp:
            f1s.append(2 * tp / (2 * tp + fp + fn))
    return {"accuracy": round(float((p == y).mean()), 4), "macro_f1": round(float(np.mean(f1s)), 4),
            "n_eval": int(len(y)), "recall_per_class": recalls}


def load_production_model():
    m = create_model(num_classes=NC, pretrained=False)
    m.load_state_dict(torch.load(C.ARTIFACTS_DIR / "best_model.pt", map_location="cpu", weights_only=True))
    return m


# ------------------------------------------------------------------ entraînement
def _epoch(model, loader, opt, crit, backbone_frozen):
    if backbone_frozen:
        model.eval(); model.fc.train()           # BatchNorm figée pendant le warm-up, Dropout actif
    else:
        model.train()
    total = 0.0
    for x, y in loader:
        x, y = x.to(DEVICE), y.to(DEVICE)
        opt.zero_grad()
        loss = crit(model(x), y)
        loss.backward()
        opt.step()
        total += loss.item() * len(y)
    return total / len(loader.dataset)


def transfer_learn(train_samples, has_base_data):
    """Part des poids du modèle EN PRODUCTION (transfer learning) : warm-up de la tête, puis fine-tuning."""
    model = load_production_model().to(DEVICE)
    loader = DataLoader(ListDataset(train_samples, get_train_transform()), batch_size=C.BATCH_SIZE,
                        shuffle=True, drop_last=len(train_samples) > C.BATCH_SIZE)
    crit = nn.CrossEntropyLoss()

    freeze_backbone(model, True)
    opt = torch.optim.Adam(model.fc.parameters(), lr=C.LR_HEAD)
    for e in range(C.EPOCHS_WARMUP):
        log.info("warm-up %d/%d  loss=%.4f", e + 1, C.EPOCHS_WARMUP, _epoch(model, loader, opt, crit, True))

    freeze_backbone(model, False)
    lr = C.LR_FINETUNE if has_base_data else C.LR_FINETUNE * 0.3      # prudence sans dataset d'origine
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(C.EPOCHS_FINETUNE, 1))
    for e in range(C.EPOCHS_FINETUNE):
        l = _epoch(model, loader, opt, crit, False); sched.step()
        log.info("fine-tuning %d/%d  loss=%.4f", e + 1, C.EPOCHS_FINETUNE, l)
    return model.eval().cpu()


# ------------------------------------------------------------------ artefacts
def build_ood_reference(model, train_samples):
    loader = DataLoader(ListDataset(train_samples, get_val_test_transform()), batch_size=64)
    model.to(DEVICE).eval()
    centroids, feats, labels = compute_class_centroids(model, loader, DEVICE, NC)
    pca = fit_pca(feats, n_components=min(50, feats.shape[0] - 1, feats.shape[1]))
    feats_r, centroids_r = apply_pca(feats, pca), apply_pca(centroids, pca)
    inv_cov = compute_shared_covariance(feats_r, labels, centroids_r)
    thresholds, _ = compute_distance_threshold(feats_r, labels, centroids_r, inv_cov, percentile=95)
    msp = compute_msp_threshold(model, loader, DEVICE, percentile=5)
    model.cpu()
    return {"centroids_reduced": centroids_r, "thresholds_reduced": thresholds, "inv_covariance": inv_cov,
            "pca": pca, "msp_threshold": float(msp)}


def decide(prod, cand):
    """Déploiement conditionnel : le candidat doit être satisfaisant ET ne pas régresser."""
    reasons = []
    if cand["accuracy"] < C.MIN_ACCURACY:
        reasons.append(f"accuracy {cand['accuracy']:.3f} < minimum requis {C.MIN_ACCURACY:.3f}")
    if cand["accuracy"] < prod["accuracy"] - C.ACCURACY_TOLERANCE:
        reasons.append(f"régression d'accuracy ({cand['accuracy']:.3f} vs {prod['accuracy']:.3f} en production)")
    if cand["macro_f1"] < prod["macro_f1"] - C.F1_TOLERANCE:
        reasons.append(f"régression du F1 macro ({cand['macro_f1']:.3f} vs {prod['macro_f1']:.3f})")
    return not reasons, reasons


# ------------------------------------------------------------------ orchestration
def run_cycle(cycle_id: int):
    db = SessionLocal()
    cycle = db.get(TrainingCycle, cycle_id)

    def finish(status, message, **kw):
        cycle.status, cycle.message, cycle.finished_at = status, message, utcnow()
        for k, v in kw.items():
            setattr(cycle, k, v)
        db.commit()

    try:
        # 1-2. seuil + nouvelles images validées (instantané : celles ajoutées pendant le cycle attendront le suivant)
        new = db.query(TrainingSample).filter(*dataset.counted_filter()).all()
        if len(new) < C.RETRAIN_THRESHOLD:
            return finish("failed", f"Seuil non atteint ({len(new)}/{C.RETRAIN_THRESHOLD}).")
        new_ids = [s.id for s in new]
        cycle.n_new_samples = len(new); db.commit()

        # 3-4. intégration au dataset GLOBAL = dataset d'origine + toutes les images validées (anciennes incluses)
        all_s = db.query(TrainingSample).all()
        base_train, base_eval = scan_folder(C.BASE_TRAIN_DIR), scan_folder(C.BASE_EVAL_DIR)
        train = base_train + [(C.abs_path(s.image_path), CLASS_NAMES.index(s.label)) for s in all_s if not s.is_holdout]
        evals = base_eval + [(C.abs_path(s.image_path), CLASS_NAMES.index(s.label)) for s in all_s if s.is_holdout]
        notes = []
        if not base_train:
            notes.append("ATTENTION : BASE_TRAIN_DIR absent, entraînement sur les seules images validées (risque d'oubli).")
        if len(evals) < C.MIN_EVAL_SAMPLES:
            return finish("failed", f"Jeu d'évaluation trop petit ({len(evals)} < {C.MIN_EVAL_SAMPLES}) : aucune décision fiable possible.")
        counts = np.bincount([l for _, l in train], minlength=NC)
        missing = [CLASS_NAMES[i] for i in range(NC) if counts[i] < 2]
        if missing:
            return finish("failed", f"Classes sans images d'entraînement : {missing}. Montez le dataset d'origine (BASE_TRAIN_DIR).")
        log.info("train=%d  eval=%d  (nouvelles=%d)", len(train), len(evals), len(new))

        # 5. transfer learning depuis le modèle en production
        candidate = transfer_learn(train, bool(base_train))

        # 6. évaluation et comparaison sur le MÊME jeu d'évaluation
        prod_m, cand_m = evaluate(load_production_model(), evals), evaluate(candidate, evals)
        cycle.production_metrics, cycle.candidate_metrics = prod_m, cand_m; db.commit()

        # artefacts du candidat : température + référence OOD recalibrées ; seuils qualité inchangés
        eval_loader = DataLoader(ListDataset(evals, get_val_test_transform()), batch_size=C.BATCH_SIZE)
        temperature = fit_temperature(candidate.to(DEVICE), eval_loader, DEVICE)
        ood_ref = build_ood_reference(candidate, train)
        candidate.cpu()

        number = model_registry.next_number(db)
        vdir = C.MODEL_VERSIONS_DIR / f"v{number}"
        vdir.mkdir(parents=True, exist_ok=True)
        torch.save(candidate.state_dict(), vdir / "best_model.pt")
        torch.save(ood_ref, vdir / "ood_reference.pt")
        shutil.copy2(C.ARTIFACTS_DIR / "quality_thresholds.pkl", vdir / "quality_thresholds.pkl")
        (vdir / "temperature.json").write_text(json.dumps({"temperature": temperature}))
        (vdir / "metrics.json").write_text(json.dumps({"candidate": cand_m, "production": prod_m}, indent=2))

        # 7-8. déploiement conditionnel ; l'ancienne version reste archivée dans model_versions/
        ok, reasons = decide(prod_m, cand_m)
        mv = ModelVersion(number=number, name=f"v{number}", status="archived" if ok else "rejected",
                          source=f"cycle {cycle.id}", path=str(vdir.relative_to(C.STORAGE_DIR)), metrics=cand_m)
        db.add(mv); db.commit()
        if ok:
            model_registry.activate(db, mv)

        # 9. remise à zéro du compteur : ces images ne sont plus "nouvelles"
        db.query(TrainingSample).filter(TrainingSample.id.in_(new_ids)).update({"cycle_id": cycle.id}, synchronize_session=False)
        db.commit()

        summary = (f"Production : acc {prod_m['accuracy']:.3f} / F1 {prod_m['macro_f1']:.3f} — "
                   f"candidat {mv.name} : acc {cand_m['accuracy']:.3f} / F1 {cand_m['macro_f1']:.3f} (n={cand_m['n_eval']}). ")
        if ok:
            finish("deployed", summary + f"{mv.name} déployé. " + " ".join(notes), deployed=True, model_version=mv.name)
        else:
            finish("rejected", summary + "Non déployé : " + " ; ".join(reasons) + ". Modèle en production conservé. " + " ".join(notes),
                   model_version=mv.name)
    except Exception as e:
        log.exception("Cycle %s en échec", cycle_id)
        db.rollback()
        finish("failed", f"Erreur : {e}")      # compteur NON remis à zéro : le cycle sera retenté
    finally:
        db.close()
