"""Tests sans torch ni modèle : on injecte un faux module app.ml.inference."""
import io
import os
import sys
import tempfile
import types

import numpy as np
import pytest
from PIL import Image

_tmp = tempfile.mkdtemp()
os.environ.update({"STORAGE_DIR": _tmp, "ADMIN_USERNAME": "admin", "ADMIN_PASSWORD": "motdepasse-test-1",
                   "RETRAIN_THRESHOLD": "3", "AUTO_RETRAIN": "true", "RATE_LIMIT_IMAGES_PER_MIN": "1000"})
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app.classes import CLASS_NAMES  # noqa: E402


class FakeEngine:
    def run(self, img):
        w = img.size[0]
        if w == 10:      # image "floue"
            return {"stage": "quality_rejected", "quality_issues": ["Image floue"], "quality_metrics": {"sharpness": np.float64(3.2)}}
        if w == 20:      # hors sujet
            return {"stage": "ood_rejected", "quality_metrics": {"sharpness": np.float32(90)},
                    "ood_detail": {"is_ood": True, "predicted_class": "healthy", "confidence": np.float64(.4), "distance_ratio": 2.1}}
        probs = {c: 0.01 for c in CLASS_NAMES}; probs["leaf_spots"] = 0.92
        return {"stage": "success", "quality_metrics": {"sharpness": 80.0}, "ood_detail": {"is_ood": False},
                "predicted_class": "leaf_spots", "confidence": 0.92, "probabilities": probs,
                "gradcam_overlay": np.zeros((224, 224, 3), np.uint8)}


fake = types.ModuleType("app.ml.inference")
fake.CLASS_NAMES = CLASS_NAMES
fake._inference_engine = None
fake.get_inference_engine = lambda: FakeEngine()
sys.modules["app.ml.inference"] = fake


def png(width, color=(30, 120, 40)):
    b = io.BytesIO(); Image.new("RGB", (width, 40), color).save(b, "PNG"); return b.getvalue()


@pytest.fixture(scope="session")
def client():
    from fastapi.testclient import TestClient
    from app.main import app
    with TestClient(app) as c:
        yield c


@pytest.fixture(scope="session")
def auth(client):
    r = client.post("/api/admin/login", json={"username": "admin", "password": "motdepasse-test-1"})
    assert r.status_code == 200
    return {"Authorization": "Bearer " + r.json()["token"]}
