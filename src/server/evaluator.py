"""
ModelEvaluator — evaluación final del modelo federado sobre el test global.

Toma el modelo global final, lo evalúa sobre el conjunto de test GLOBAL de
ChestX-ray14 y reporta AUC macro, AUC por patología, accuracy,
precision/recall/F1 y la pérdida; exporta los pesos a .pth + metadatos; y
persiste el resultado en MODEL_EVALUATIONS.

El agregador (imagen liviana, sin torch) guarda los parámetros del modelo
final como .npz en el volumen de modelos. Este evaluador corre en la imagen
del cliente (que ya tiene torch + el dataset) y levanta ese .npz para hacer
la inferencia — evita duplicar la imagen pesada solo para evaluar.

Uso (post-federación):
    docker compose -f docker/docker-compose.yml run --rm evaluator
"""
import json
import logging
import os
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import torch
import torch.nn as nn
from filelock import FileLock
from torch.utils.data import DataLoader

from src.common import db
from src.common.dataset import ChestXrayDataset, PATHOLOGIES
from src.common.db import MetricsRepository
from src.common.metrics import multilabel_report
from src.common.model import build_model
from src.common.seed import set_seeds, seed_worker
from src.common.torch_utils import get_device, apply_params

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [EVAL] %(levelname)s %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

GPU_LOCK   = Path(os.environ.get("GPU_LOCK_PATH", "/tmp/gpu.lock"))
MODELS_DIR = Path(os.environ.get("TFG_MODELS_DIR", "/app/models"))
ARQUITECTURA = "ResNet-18 (GroupNorm, 1 canal, 14 salidas)"


def _load_params_npz(path: Path) -> List[np.ndarray]:
    """Levanta los parámetros del modelo final en el orden de model.parameters()."""
    npz = np.load(path)
    return [npz[k] for k in sorted(npz.files)]  # claves p00000, p00001, ... ordenadas


class ModelEvaluator:
    """Evalúa el modelo final sobre el test y persiste la evaluación."""

    def __init__(self, repo: MetricsRepository, model: nn.Module,
                 test_loader: DataLoader, device: torch.device):
        self.repo = repo
        self.model = model
        self.test_loader = test_loader
        self.device = device
        self.criterion = nn.BCEWithLogitsLoss()

    def evaluar_sobre_test(self) -> Dict:
        """Inferencia sobre el test completo. Devuelve el reporte de métricas + loss."""
        self.model.to(self.device).eval()
        ys: List[np.ndarray] = []
        ps: List[np.ndarray] = []
        total_loss, n_batches = 0.0, 0
        with torch.no_grad():
            for imgs, labels in self.test_loader:
                imgs, labels = imgs.to(self.device), labels.to(self.device)
                logits = self.model(imgs)
                total_loss += self.criterion(logits, labels).item()
                n_batches += 1
                ps.append(torch.sigmoid(logits).cpu().numpy())
                ys.append(labels.cpu().numpy())
        y_true = np.concatenate(ys)
        y_score = np.concatenate(ps)
        rep = multilabel_report(y_true, y_score, PATHOLOGIES)
        rep["loss"] = total_loss / max(n_batches, 1)
        rep["n_test"] = int(y_true.shape[0])
        return rep

    def exportar_pesos(self, path: Path) -> int:
        """Guarda los pesos .pth. Devuelve el número de parámetros."""
        torch.save(self.model.state_dict(), path)
        return sum(p.numel() for p in self.model.parameters())

    def persistir(self, run_id: str, rep: Dict, weights_path: str, num_parametros: int) -> None:
        auc = rep["auc_macro"]
        self.repo.guardar_evaluacion(
            run_id=run_id,
            auc_global=auc if auc is not None else None,
            auc_por_patologia=rep["auc_per_pathology"],
            precision_global=rep["precision_macro"],
            recall_global=rep["recall_macro"],
            f1_global=rep["f1_macro"],
            path_modelo_exportado=weights_path,
            arquitectura=ARQUITECTURA,
            num_parametros=num_parametros,
        )


def _resolver_run_id() -> str:
    rid = os.environ.get("TFG_RUN_ID")
    if rid:
        return rid
    # El DP termina en 'detenido_privacidad' (presupuesto agotado), no 'completado'.
    terminales = {db.ESTADO_COMPLETADO, db.ESTADO_DETENIDO_PRIVACIDAD}
    for e in db.list_experiments():            # ordenados por rowid DESC
        if e["estado"] in terminales:
            return e["run_id"]
    raise SystemExit("No hay experimento terminal para evaluar. Corré la federación primero.")


def _resolver_run_id_daemon(repo: MetricsRepository, poll: float) -> str:
    """Espera (bloqueante) a que el panel marque solicitar_evaluacion=1 sobre un
    experimento terminal (mismo patron reactivo que Aggregator --daemon)."""
    log.info("Evaluador en MODO DAEMON: esperando ordenes de evaluacion del panel (poll=%.1fs).", poll)
    while True:
        exp = repo.obtener_evaluacion_pendiente()
        if exp is None:
            time.sleep(poll)
            continue
        run_id = exp["run_id"]
        if not repo.consumir_evaluacion(run_id):
            continue  # otro proceso tomo la orden (consumo atomico, sin doble disparo)
        return run_id


def _imprimir_resumen(run_id: str, rep: Dict, seed: int, pth: Path, n_params: int) -> None:
    print("\n" + "=" * 70)
    print(f"  EVALUACIÓN DEL MODELO — run_id={run_id} | seed={seed} | N_test={rep['n_test']}")
    print("=" * 70)
    print("\n[Métricas globales sobre el test]")
    print(f"  AUC global (macro)  : {rep['auc_macro']:.4f}")
    print(f"  Accuracy global     : {rep['accuracy']:.4f}")
    print(f"  Precision global    : {rep['precision_macro']:.4f}")
    print(f"  Recall global       : {rep['recall_macro']:.4f}")
    print(f"  F1 global           : {rep['f1_macro']:.4f}")
    print(f"  Loss global final   : {rep['loss']:.4f}")
    print("\n[AUC por patología | positivos en test]")
    for p in PATHOLOGIES:
        auc = rep["auc_per_pathology"][p]
        auc_s = f"{auc:.4f}" if auc is not None else "  n/d "
        print(f"  {p:20s}  AUC={auc_s}   positivos={rep['positives_per_pathology'][p]}")
    print(f"\n[Artefactos]  pesos={pth}  ({n_params:,} parámetros)")
    print("=" * 70 + "\n")


def _evaluar_run(repo: MetricsRepository, run_id: str, seed: int, model_tag: str) -> None:
    """Evalua UN experimento terminal sobre el test global y persiste el resultado.
    Compartido por el modo one-shot (CLI directo) y el modo daemon (reactivo)."""
    npz_path = MODELS_DIR / f"{run_id}_params.npz"
    if not npz_path.exists():
        raise SystemExit(f"No se encontró el modelo final: {npz_path}")
    log.info("Evaluando run_id='%s' | pesos=%s", run_id, npz_path)

    device = get_device()
    model = build_model(pretrained=False)  # se sobrescribe con los pesos entrenados
    apply_params(model, _load_params_npz(npz_path))

    test_ds = ChestXrayDataset("test")
    loader = DataLoader(
        test_ds, batch_size=64, shuffle=False, num_workers=2,
        pin_memory=(device.type == "cuda"), worker_init_fn=seed_worker,
    )
    log.info("Test set: %d imágenes.", len(test_ds))

    evaluator = ModelEvaluator(repo, model, loader, device)
    log.info("Esperando lock de GPU para evaluar...")
    with FileLock(str(GPU_LOCK)):
        rep = evaluator.evaluar_sobre_test()

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    pth = MODELS_DIR / f"modelo_{model_tag}_seed{seed}.pth"
    n_params = evaluator.exportar_pesos(pth)
    evaluator.persistir(run_id, rep, str(pth), n_params)

    # Sidecar de metadatos junto a los pesos (arquitectura, métricas, run_id de origen).
    meta = {
        "run_id": run_id, "seed": seed, "arquitectura": ARQUITECTURA,
        "num_parametros": n_params, "weights_path": str(pth),
        "metrics": {k: rep[k] for k in
                    ("auc_macro", "accuracy", "precision_macro", "recall_macro",
                     "f1_macro", "loss", "n_test")},
        "auc_por_patologia": rep["auc_per_pathology"],
        "positivos_por_patologia": rep["positives_per_pathology"],
    }
    (MODELS_DIR / f"modelo_{model_tag}_seed{seed}.meta.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False))

    _imprimir_resumen(run_id, rep, seed, pth, n_params)
    log.info("Evaluación persistida en MODEL_EVALUATIONS para run_id='%s'.", run_id)


def main(daemon: bool = False, poll: float = 5.0) -> None:
    seed = int(os.environ.get("TFG_SEED", "42"))
    # Etiqueta de condicion para el nombre del artefacto (baseline_sinDP / federado_DP_eps8 / ...)
    model_tag = os.environ.get("TFG_MODEL_TAG", "baseline_sinDP")
    set_seeds(seed)
    repo = MetricsRepository()

    if not daemon:
        # Modo one-shot (CLI / corridas directas de baseline o DP).
        run_id = _resolver_run_id()
        _evaluar_run(repo, run_id, seed, model_tag)
        return

    # Modo DAEMON: espera que el panel marque solicitar_evaluacion=1 sobre un
    # experimento terminal, evalua, y sigue esperando la proxima orden.
    # El nombre del artefacto es POR EXPERIMENTO (modelo_<run_id>_seed42.pth): una etiqueta
    # fija haria que cada evaluacion pedida desde el panel pisara la anterior, incluidos
    # los modelos de referencia de la tesis (modelo_baseline_sinDP_seed42.pth, etc.).
    while True:
        run_id = _resolver_run_id_daemon(repo, poll)
        log.info("Orden de evaluación recibida: run_id='%s'.", run_id)
        _evaluar_run(repo, run_id, seed, run_id)
        log.info("Evaluación de '%s' finalizada. Volviendo a esperar órdenes.", run_id)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Evaluador del modelo federado final")
    parser.add_argument("--daemon", action="store_true",
                        help="Modo reactivo: espera ordenes del panel (solicitar_evaluacion)")
    parser.add_argument("--poll", type=float, default=5.0,
                        help="Intervalo de polleo del daemon (s)")
    args = parser.parse_args()
    main(args.daemon, args.poll)
