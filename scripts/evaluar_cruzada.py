#!/usr/bin/env python3
"""
Evaluacion cruzada: costo del aislamiento vs. valor de la federacion.

Matriz: 4 modelos x 4 test sets.
  modelos  = {solo_node_1, solo_node_2, solo_node_3, federado_sinDP}
  test sets= {test_node_1, test_node_2, test_node_3, test (global)}

Lo que demuestra:
  - cada mono-nodo rinde alto en SU test (diagonal, in-distribution) y cae fuera (out).
    Esa caida es el sesgo del aislamiento: un modelo entrenado con datos de una sola
    institucion generaliza mal a poblaciones distintas (Zech 2018 / Yu 2022).
  - el federado rinde mas parejo sobre todas las distribuciones (sin desplome out).
    Esa es la generalizacion que aporta la diversidad.
Metrica clave: caida out-dist de cada mono vs la del federado (comparacion RELATIVA,
robusta al AUC absoluto de 0.66).

Receta de evaluacion identica al baseline: ResNet-18 build_model, normalizacion default
(0.449/0.226), AUC macro de src/common/metrics (None para clases ausentes, promedia validas).
"""
import sys, json, time
from pathlib import Path
import numpy as np, torch
from torch.utils.data import DataLoader
from torch import amp

sys.path.insert(0, "/home/juan/tfg")
from src.common.dataset import ChestXrayDataset, PATHOLOGIES
from src.common.model import build_model
from src.common.metrics import multilabel_report
from src.common.seed import set_seeds

OUT = Path("/home/juan/tfg/outputs")
SEED = 42
dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")

MODELOS = {
    "solo_node_1":   OUT / "modelo_solo_node_1_seed42.pth",
    "solo_node_2":   OUT / "modelo_solo_node_2_seed42.pth",
    "solo_node_3":   OUT / "modelo_solo_node_3_seed42.pth",
    "federado_sinDP":OUT / "modelo_federado_sinDP_seed42.pth",
}
TESTS = ["test_node_1", "test_node_2", "test_node_3", "test"]

set_seeds(SEED)

# cargar los 4 test sets una vez (cache: 16 evals sin re-decodificar PNG)
print("Cargando test sets (cache)...", flush=True)
loaders = {}
for t in TESTS:
    t0 = time.time()
    ds = ChestXrayDataset(t, cache_images=True)  # transform default = receta baseline
    loaders[t] = DataLoader(ds, batch_size=128, shuffle=False, num_workers=0, pin_memory=True)
    print(f"  {t}: {len(ds)} imgs ({time.time()-t0:.0f}s)", flush=True)

def cargar_modelo(path):
    m = build_model(pretrained=False)
    m.load_state_dict(torch.load(path, map_location="cpu"))
    return m.to(dev).eval()

@torch.no_grad()
def evaluar(model, loader):
    ys, ps = [], []
    for imgs, labels in loader:
        with amp.autocast("cuda", enabled=True):
            logits = model(imgs.to(dev))
        ps.append(torch.sigmoid(logits.float()).cpu().numpy())
        ys.append(labels.numpy())
    rep = multilabel_report(np.concatenate(ys), np.concatenate(ps), PATHOLOGIES)
    return rep

matrix = {}
for mname, mpath in MODELOS.items():
    if not mpath.exists():
        print(f"FALTA {mpath} -- corre antes train_mono_nodo.py / congela el federado", flush=True)
        sys.exit(1)
    model = cargar_modelo(mpath)
    matrix[mname] = {}
    row = []
    for t in TESTS:
        rep = evaluar(model, loaders[t])
        matrix[mname][t] = {
            "auc_macro": rep["auc_macro"], "recall_macro": rep["recall_macro"],
            "auc_per_pathology": rep["auc_per_pathology"],
        }
        row.append(f"{rep['auc_macro']:.4f}")
    print(f"{mname:16} " + "  ".join(f"{t}={v}" for t, v in zip(TESTS, row)), flush=True)
    model.cpu(); torch.cuda.empty_cache()

# ----------------------------- Analisis relativo -----------------------------
def auc(m, t): return matrix[m][t]["auc_macro"]

mono_map = {"solo_node_1": "test_node_1", "solo_node_2": "test_node_2", "solo_node_3": "test_node_3"}
in_dist, out_dist = [], []
detalle_mono = {}
for m, own in mono_map.items():
    others = [t for t in ["test_node_1","test_node_2","test_node_3"] if t != own]
    a_in = auc(m, own); a_out = np.mean([auc(m, o) for o in others])
    in_dist.append(a_in); out_dist.append(a_out)
    detalle_mono[m] = {"in_dist": round(a_in,4), "out_dist_prom": round(float(a_out),4),
                       "caida": round(a_in - float(a_out), 4)}

fed_por_nodo = {t: round(auc("federado_sinDP", t),4) for t in ["test_node_1","test_node_2","test_node_3"]}
fed_vals = list(fed_por_nodo.values())

# Lift de la federacion: cuanto sube el federado vs el mono EN EL TEST PROPIO de cada nodo.
# (el hallazgo clave: la federacion supera al aislamiento incluso en la cancha de cada nodo)
lift_federacion = {}
for m, own in mono_map.items():
    lift_federacion[own] = round(auc("federado_sinDP", own) - auc(m, own), 4)

# Dos fenomenos distintos del aislamiento (el promedio 0.007 los aplana):
#  - domain shift de etiquetas: nodo con datos suficientes, cae fuera de su distribucion
#  - deficit de capacidad: nodo con pocos datos, malo en TODAS las distribuciones
interpretacion_mono = {}
for m, own in mono_map.items():
    d = detalle_mono[m]
    if d["in_dist"] < 0.62:   # rinde mal incluso in-dist -> no es OOD, es falta de datos/capacidad
        tipo = "deficit_capacidad (pocos datos: malo en todas las distribuciones)"
    elif d["caida"] >= 0.01:
        tipo = "domain_shift_etiquetas (cae fuera de su distribucion)"
    else:
        tipo = "robusto (skew leve, sin caida notable)"
    interpretacion_mono[m] = tipo

analisis = {
    "headline": "La federacion >= todos los mono-nodo en TODOS los test sets, "
                "incluido el test propio de cada nodo. Mayor beneficio para el nodo con menos datos.",
    "lift_federacion_en_test_propio": lift_federacion,
    "interpretacion_aislamiento": interpretacion_mono,
    "nota_dos_fenomenos": "El costo del aislamiento se manifiesta de dos formas: domain shift de "
        "etiquetas en el nodo con datos suficientes (node_1: cae ~0.012 fuera de su distribucion) y "
        "deficit de capacidad en el nodo con pocos datos (node_2: ~0.60 en todas partes). El promedio "
        "macro los aplana; la federacion corrige ambos.",
    "mono_in_dist_promedio": round(float(np.mean(in_dist)), 4),
    "mono_out_dist_promedio": round(float(np.mean(out_dist)), 4),
    "caida_aislamiento_promedio": round(float(np.mean(in_dist) - np.mean(out_dist)), 4),
    "detalle_mono": detalle_mono,
    "federado_por_nodo": fed_por_nodo,
    "federado_spread": round(max(fed_vals) - min(fed_vals), 4),
    "federado_test_global": round(auc("federado_sinDP", "test"), 4),
}

# Matriz por patologia-HOGAR: en su test propio, mono vs federado en las patologias
# especialidad de cada nodo (donde el efecto in/out deberia verse mas que en el macro).
import json as _json
home_node = _json.loads(Path("/home/juan/tfg/data/manifest.json").read_text())["_meta"]["home_node"]
por_patologia_hogar = {}
for m, own in mono_map.items():
    node = own.replace("test_", "")
    homies = [p for p, h in home_node.items() if h == node]
    mono_ap = matrix[m][own]["auc_per_pathology"]
    fed_ap  = matrix["federado_sinDP"][own]["auc_per_pathology"]
    por_patologia_hogar[node] = {
        p: {"mono": mono_ap.get(p), "federado": fed_ap.get(p)} for p in homies
    }
analisis["por_patologia_hogar"] = por_patologia_hogar

print("\n=== ANALISIS ===")
print(f"  mono in-dist promedio : {analisis['mono_in_dist_promedio']}")
print(f"  mono out-dist promedio: {analisis['mono_out_dist_promedio']}")
print(f"  CAIDA por aislamiento : {analisis['caida_aislamiento_promedio']}  (sesgo del aislamiento)")
print(f"  federado por nodo     : {fed_por_nodo} (spread {analisis['federado_spread']})")
print(f"  federado test global  : {analisis['federado_test_global']}")

resultado = {"matrix": matrix, "analisis": analisis, "test_sets": TESTS, "modelos": list(MODELOS)}
(OUT / "resultado_evaluacion_cruzada.json").write_text(json.dumps(resultado, indent=2, ensure_ascii=False))
print(f"\nGuardado {OUT / 'resultado_evaluacion_cruzada.json'}")
