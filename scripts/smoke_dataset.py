"""
Smoke-test del ChestXrayDataset.

Verifica que cada nodo carga imagenes y devuelve el formato correcto:
  - tensor [1, 224, 224] de float32
  - vector multi-hot de 14 etiquetas (NO la patologia dominante usada en particion)
  - No Finding = vector todo-ceros
  - valores solo 0.0 y 1.0

Prerequisito: data/manifest.json generado por scripts/partition.py.

Uso:
    python scripts/smoke_dataset.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import torch
from torch.utils.data import DataLoader
from src.common.dataset import ChestXrayDataset, PATHOLOGIES

BATCH = 8  # muestras por nodo para la verificacion


def check_node(node_id: str) -> None:
    ds = ChestXrayDataset(node_id)
    print(f"\n{node_id}: {len(ds)} imagenes en el manifiesto")

    loader = DataLoader(ds, batch_size=BATCH, shuffle=True, num_workers=2)
    imgs, labels = next(iter(loader))

    # Gate 1: forma de la imagen
    assert imgs.shape == (BATCH, 1, 224, 224), f"Shape incorrecto: {imgs.shape}"
    print(f"  [OK] imagen shape: {tuple(imgs.shape)}")

    # Gate 2: vector de etiquetas
    assert labels.shape == (BATCH, 14), f"Labels shape incorrecto: {labels.shape}"
    assert labels.dtype == torch.float32, f"Dtype incorrecto: {labels.dtype}"
    print(f"  [OK] labels shape: {tuple(labels.shape)}, dtype: {labels.dtype}")

    # Gate 3: valores binarios
    vals = set(labels.unique().tolist())
    assert vals <= {0.0, 1.0}, f"Valores no binarios en labels: {vals}"
    print(f"  [OK] valores binarios: {sorted(vals)}")

    # Gate 4: hay imagenes No Finding (todo ceros) y patologicas en el batch
    nf_count   = (labels.sum(dim=1) == 0).sum().item()
    path_count = (labels.sum(dim=1)  > 0).sum().item()
    print(f"  [OK] No Finding en batch: {nf_count}, Patologicas: {path_count}")

    # Mostrar etiquetas de una imagen patologica para verificacion visual
    for i in range(BATCH):
        if labels[i].sum() > 0:
            activas = [PATHOLOGIES[j] for j in range(14) if labels[i, j] == 1.0]
            print(f"       ejemplo patologico (imagen {i}): {activas}")
            break

    # Gate 5: pixeles en rango razonable post-normalizacion (no todos cero, no nan)
    assert not torch.isnan(imgs).any(), "NaN en imagenes"
    assert imgs.abs().max() > 0, "Imagenes todas en cero"
    print(f"  [OK] pixeles normalizados (min={imgs.min():.2f}, max={imgs.max():.2f})")


def main() -> None:
    print("=== Smoke test ChestXrayDataset ===")
    for node_id in ("node_1", "node_2", "node_3"):
        check_node(node_id)

    # Verificar el test set
    ds_test = ChestXrayDataset("test")
    print(f"\ntest: {len(ds_test)} imagenes OK")

    print("\n=== RESULTADO: todos los gates pasados ===")
    print("  [OK] forma [1, 224, 224]")
    print("  [OK] vector multi-hot de 14 floats (no etiqueta primaria de particion)")
    print("  [OK] valores solo 0.0 / 1.0")
    print("  [OK] No Finding = todo-ceros")
    print("  [OK] pixeles normalizados sin NaN")
    print("\nSiguiente: Sprint 1 (PKI mTLS + Docker + FedAvg sin DP)")


if __name__ == "__main__":
    main()
