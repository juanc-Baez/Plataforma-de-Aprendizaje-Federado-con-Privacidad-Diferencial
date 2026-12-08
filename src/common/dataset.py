"""
Dataset de ChestX-ray14 para un nodo (o para el test global).

Cada elemento es (imagen [1, 224, 224], vector de 14 etiquetas 0/1). No Finding es
el vector en cero. Las etiquetas son las del CSV; la patología dominante que usa
partition.py para repartir pacientes no se usa para entrenar.
"""
import csv
import json
from pathlib import Path

import numpy as np
import torch
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

# Orden de las 14 patologías; tiene que ser el mismo que en partition.py y en las métricas.
PATHOLOGIES = [
    "Atelectasis", "Cardiomegaly", "Effusion", "Infiltration", "Mass", "Nodule",
    "Pneumonia", "Pneumothorax", "Consolidation", "Edema", "Emphysema", "Fibrosis",
    "Pleural_Thickening", "Hernia",
]
PATHOLOGY_TO_IDX = {p: i for i, p in enumerate(PATHOLOGIES)}

_DATA_DIR = Path(__file__).parent.parent.parent / "data"

_DEFAULT_TRANSFORM = transforms.Compose([
    transforms.ToTensor(),                           # PIL "L" -> [1, 224, 224] en [0, 1]
    transforms.Normalize(mean=[0.449], std=[0.226]), # equivalente escala de grises de ImageNet
])


class ChestXrayDataset(Dataset):

    def __init__(
        self,
        node_id: str,
        manifest_path: Path | None = None,
        data_dir: Path | None = None,
        transform=None,
        cache_images: bool = False,
    ):
        """
        node_id:       "node_1", "node_2", "node_3" o "test".
        manifest_path: ruta a manifest.json (default: data/manifest.json).
        data_dir:      directorio raiz de data/ (default: detectado relativo a este archivo).
        transform:     override del transform de imagen (default: ToTensor + Normalize).
        cache_images:  si True, carga el shard decodificado en RAM una sola vez, así no
                       se decodifican los PNG en cada ronda. Ocupa unos 50 KB por imagen
                       (node_1, 10 mil imágenes, ~0,5 GB). Para evaluar una sola vez no
                       conviene.
        """
        data_dir = Path(data_dir) if data_dir else _DATA_DIR
        manifest_path = Path(manifest_path) if manifest_path else data_dir / "manifest.json"
        images_dir = data_dir / "images-224" / "images-224"

        with open(manifest_path) as f:
            manifest = json.load(f)
        if node_id == "_meta" or node_id not in manifest:
            raise ValueError(f"node_id '{node_id}' no existe en el manifiesto.")

        self.filenames  = manifest[node_id]
        self.images_dir = images_dir
        self.transform  = transform or _DEFAULT_TRANSFORM

        # Cargar todas las etiquetas del CSV en memoria de una vez.
        # El CSV pesa ~8 MB; es mucho mas eficiente que releerlo por imagen.
        self.labels: dict[str, list[float]] = {}
        csv_path = data_dir / "Data_Entry_2017.csv"
        with open(csv_path, newline="") as f:
            for row in csv.DictReader(f):
                fn       = row["Image Index"].strip()
                findings = row["Finding Labels"].strip()
                vec = [0.0] * 14
                for finding in findings.split("|"):
                    idx = PATHOLOGY_TO_IDX.get(finding.strip())
                    if idx is not None:
                        vec[idx] = 1.0
                # No Finding queda como vec de ceros (ningun idx coincide)
                self.labels[fn] = vec

        # Cache opcional del shard decodificado (modo "L", uint8 [H, W]) en RAM.
        self._cache: list | None = None
        if cache_images:
            self._cache = [
                np.asarray(Image.open(self.images_dir / fn).convert("L"), dtype=np.uint8)
                for fn in self.filenames
            ]

    def __len__(self) -> int:
        return len(self.filenames)

    def __getitem__(self, idx: int):
        fn = self.filenames[idx]
        if self._cache is not None:
            img = Image.fromarray(self._cache[idx], mode="L")    # sin re-decodificar el PNG
        else:
            img = Image.open(self.images_dir / fn).convert("L")  # forzar escala de grises
        img = self.transform(img)                                # -> [1, 224, 224]
        label = torch.tensor(self.labels[fn], dtype=torch.float32)  # -> [14]
        return img, label
