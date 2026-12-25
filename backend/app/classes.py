"""Classes du modèle — l'ordre DOIT être identique à app/ml/inference.py (vérifié au démarrage)."""

CLASS_NAMES = [
    "black_scorch",
    "fusarium_wilt_bayoud",
    "healthy",
    "leaf_spots",
    "magnesium_deficiency",
    "manganese_deficiency",
    "parlatoria_blanca",
    "potassium_deficiency",
    "rachis_blight",
]

CLASS_LABELS_FR = {
    "black_scorch": "Black scorch (brûlure noire)",
    "fusarium_wilt_bayoud": "Bayoud (fusariose vasculaire)",
    "healthy": "Sain",
    "leaf_spots": "Taches foliaires",
    "magnesium_deficiency": "Carence en magnésium",
    "manganese_deficiency": "Carence en manganèse",
    "parlatoria_blanca": "Cochenille blanche (Parlatoria blanca)",
    "potassium_deficiency": "Carence en potassium",
    "rachis_blight": "Brûlure du rachis (rachis blight)",
}


def label_fr(name):
    return CLASS_LABELS_FR.get(name, name) if name else None
