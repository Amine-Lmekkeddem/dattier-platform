"""Accès unique et thread-safe au moteur d'inférence (app/ml/inference.py).

torch n'est importé que paresseusement : l'API et les tests peuvent être chargés sans lui.
"""
import importlib
import logging
import threading

from app import classes

logger = logging.getLogger("engine")
_lock = threading.RLock()
_error: str | None = None
_loaded = False


class EngineUnavailable(RuntimeError):
    pass


def _module():
    return importlib.import_module("app.ml.inference")


def load_engine():
    """(Re)charge le modèle en production depuis app/ml/artifacts. Retourne l'engine ou None."""
    global _error, _loaded
    with _lock:
        try:
            mod = _module()
            mod._inference_engine = None
            engine = mod.get_inference_engine()
            if list(mod.CLASS_NAMES) != classes.CLASS_NAMES:
                raise RuntimeError("CLASS_NAMES de inference.py différent de app/classes.py")
            _error, _loaded = None, True
            logger.info("Moteur d'inférence chargé.")
            return engine
        except FileNotFoundError as e:
            _error, _loaded = str(e), False
            logger.error("Artefacts manquants : %s", e)
            return None


reload_engine = load_engine


def run(pil_image):
    with _lock:
        try:
            engine = _module().get_inference_engine()
        except FileNotFoundError as e:
            raise EngineUnavailable(str(e))
        return engine.run(pil_image)


def status():
    return {"available": _loaded, "error": _error}
