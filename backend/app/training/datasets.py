from pathlib import Path

from PIL import Image
from torch.utils.data import Dataset

from app.classes import CLASS_NAMES

EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def scan_folder(root: Path | None):
    """Dossier structuré en sous-dossiers par classe -> [(chemin, indice_de_classe)]."""
    out = []
    if not root or not Path(root).exists():
        return out
    for idx, name in enumerate(CLASS_NAMES):          # l'indice suit TOUJOURS CLASS_NAMES
        d = Path(root) / name
        if d.is_dir():
            out += [(p, idx) for p in sorted(d.rglob("*")) if p.suffix.lower() in EXTS]
    return out


class ListDataset(Dataset):
    def __init__(self, samples, transform):
        self.samples, self.transform = samples, transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, i):
        path, label = self.samples[i]
        img = Image.open(path).convert("RGB")
        return self.transform(img), label
