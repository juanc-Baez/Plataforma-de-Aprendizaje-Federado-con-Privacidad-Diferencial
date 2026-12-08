"""
Métricas multi-label, con NumPy solo para no sumar scikit-learn como dependencia.

El AUC por clase se calcula con el estadístico de Mann-Whitney (da lo mismo que
sklearn.roc_auc_score) y el macro promedia las clases donde está definido.
Precision, recall y F1 son macro con umbral 0,5. La métrica principal es el AUC:
con tantos negativos, la accuracy sale alta aunque el modelo no detecte nada.
"""
from typing import Dict, List, Sequence

import numpy as np


def _rankdata(a: np.ndarray) -> np.ndarray:
    """Rangos con empates promediados (equivalente a scipy.stats.rankdata 'average')."""
    arr = np.asarray(a, dtype=float)
    sorter = np.argsort(arr, kind="mergesort")
    inv = np.empty(len(arr), dtype=int)
    inv[sorter] = np.arange(len(arr))
    arr_sorted = arr[sorter]
    obs = np.concatenate(([True], arr_sorted[1:] != arr_sorted[:-1]))
    dense = obs.cumsum()[inv]
    count = np.concatenate((np.nonzero(obs)[0], [len(arr)]))
    return 0.5 * (count[dense] + count[dense - 1] + 1)


def roc_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    """AUC binaria. Devuelve NaN si la clase no tiene positivos o no tiene negativos."""
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    n_pos = int(y_true.sum())
    n_neg = int(len(y_true) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    ranks = _rankdata(y_score)
    r_pos = ranks[y_true == 1].sum()
    return float((r_pos - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def multilabel_report(
    y_true: np.ndarray,
    y_score: np.ndarray,
    pathologies: Sequence[str],
    threshold: float = 0.5,
) -> Dict:
    """
    Reporte completo de métricas. y_true / y_score: arrays [N, C] (C=14).
    Devuelve auc_macro, auc por patología, positivos por patología, accuracy global
    y precision/recall/F1 macro.
    """
    y_true = np.asarray(y_true)
    y_score = np.asarray(y_score)
    preds = (y_score >= threshold).astype(int)

    auc_per: Dict[str, float] = {}
    positives: Dict[str, int] = {}
    aucs: List[float] = []
    precs: List[float] = []
    recs: List[float] = []
    f1s: List[float] = []

    for i, p in enumerate(pathologies):
        yt, ys, yp = y_true[:, i], y_score[:, i], preds[:, i]
        positives[p] = int(yt.sum())
        auc = roc_auc(yt, ys)
        auc_per[p] = None if np.isnan(auc) else round(auc, 6)
        if not np.isnan(auc):
            aucs.append(auc)

        tp = int(((yp == 1) & (yt == 1)).sum())
        fp = int(((yp == 1) & (yt == 0)).sum())
        fn = int(((yp == 0) & (yt == 1)).sum())
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * prec * rec / (prec + rec) if (prec + rec) > 0 else 0.0
        precs.append(prec)
        recs.append(rec)
        f1s.append(f1)

    return {
        "auc_macro": float(np.mean(aucs)) if aucs else None,
        "auc_per_pathology": auc_per,
        "positives_per_pathology": positives,
        "accuracy": float((preds == y_true).mean()),
        "precision_macro": float(np.mean(precs)),
        "recall_macro": float(np.mean(recs)),
        "f1_macro": float(np.mean(f1s)),
    }
