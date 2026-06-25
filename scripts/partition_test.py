#!/usr/bin/env python3
"""
Particiona el TEST GLOBAL en test sets por nodo (test_node_1/2/3) para la evaluacion
cruzada de OE4 (P2: costo del aislamiento).

ADITIVO: NO toca los shards de entrenamiento (node_1/2/3) ni el test global (test).
Solo AGREGA las claves test_node_1/2/3 al manifest. Lee los parametros del propio
manifest (_meta.home_node, p_home, node_ratios, pathologies) para replicar EXACTAMENTE
el mismo proceso de ruteo que produjo los shards de train -> cada test_node_i tiene la
misma distribucion que train_node_i (in-distribution en la diagonal; out fuera de ella).

Ruteo (identico a scripts/partition.py, pero sobre el pool de TEST):
  - por paciente (cada paciente del test va a un solo test_node)
  - pacientes patologicos -> home_node de su patologia dominante, con prob. P_HOME
  - pacientes No Finding -> reparto parejo ponderado por node_ratios
  - SIN subsample y SIN cap de NF: se particiona el test COMPLETO (union = test global)

Caveat honesto (para el analisis): clases raras (Hernia 86, Fibrosis 435 en el test
global) pueden quedar con 0 positivos en el test de algun nodo -> su AUC sale None y el
macro promedia solo las clases validas (ver src/common/metrics.py). Mencionarlo al leer
la matriz cruzada.
"""
import csv, json, random, os
from collections import defaultdict, Counter
from pathlib import Path

DATA_DIR = Path(os.environ.get("TFG_DATA_DIR", str(Path.home() / "tfg" / "data")))
CSV_PATH = DATA_DIR / "Data_Entry_2017.csv"
MANIFEST = DATA_DIR / "manifest.json"
SEED = 42

with open(MANIFEST) as f:
    manifest = json.load(f)

meta        = manifest["_meta"]
PATHOLOGIES = meta["pathologies"]
HOME_NODE   = meta["home_node"]
P_HOME      = meta["params"]["p_home"]
NODE_RATIOS = meta["params"]["node_ratios"]
NODES       = list(NODE_RATIOS)
test_files  = set(manifest["test"])
print(f"Parametros del manifest: p_home={P_HOME}, nodes={NODES}, test global={len(test_files)} imgs")

# etiquetas + paciente de cada imagen
img_labels, img_patient = {}, {}
with open(CSV_PATH, newline="") as f:
    for row in csv.DictReader(f):
        fn = row["Image Index"]
        img_patient[fn] = row["Patient ID"]
        img_labels[fn]  = set(l for l in row["Finding Labels"].split("|")
                              if l and l != "No Finding")

# agrupar el test por paciente
patient_imgs = defaultdict(list)
for fn in test_files:
    patient_imgs[img_patient[fn]].append(fn)

# clasificar pacientes: NF-only vs patologico (dominante = misma regla que partition.py)
nf_patients, path_patients = [], []
for pid, imgs in patient_imgs.items():
    counts = Counter(lab for fn in imgs for lab in img_labels[fn])
    if not counts:
        nf_patients.append((pid, imgs))
    else:
        dominant = max(PATHOLOGIES, key=lambda p: (counts.get(p, 0), -PATHOLOGIES.index(p)))
        path_patients.append((pid, imgs, dominant))

random.seed(SEED)
random.shuffle(nf_patients); random.shuffle(path_patients)

# ruteo identico a partition.py
assign = {n: [] for n in NODES}
for pid, imgs, dominant in path_patients:
    home = HOME_NODE[dominant]
    weights = [P_HOME if n == home else (1 - P_HOME) / (len(NODES) - 1) for n in NODES]
    assign[random.choices(NODES, weights=weights, k=1)[0]].extend(imgs)
nf_w = [NODE_RATIOS[n] for n in NODES]
for pid, imgs in nf_patients:
    assign[random.choices(NODES, weights=nf_w, k=1)[0]].extend(imgs)

# ----------------------------- Medicion + integridad -----------------------------
def profile(filenames):
    c = Counter(); n_nf = 0
    for fn in filenames:
        labs = img_labels[fn]
        if not labs: n_nf += 1
        for lab in labs: c[lab] += 1
    return [c.get(p, 0) for p in PATHOLOGIES], len(filenames), n_nf

print(f"\n{'':22}" + "".join(f"{('test_'+n):>12}" for n in NODES))
prof = {}
for n in NODES:
    prof[n] = profile(assign[n])
print(f"{'imagenes':22}" + "".join(f"{prof[n][1]:>12}" for n in NODES))
print(f"{'% No Finding':22}" + "".join(f"{100*prof[n][2]/max(prof[n][1],1):>11.1f}%" for n in NODES))
print("-" * (22 + 12 * len(NODES)))
for i, pat in enumerate(PATHOLOGIES):
    pos = "".join(f"{prof[n][0][i]:>12}" for n in NODES)
    print(f"{pat:22}{pos}")

# integridad: union == test global, disjuntos, paciente-consistente
union = set()
overlap = 0
for n in NODES:
    s = set(assign[n])
    overlap += len(union & s)
    union |= s
print("\nIntegridad:")
print(f"  union test_node == test global: {union == test_files} ({len(union)} vs {len(test_files)})")
print(f"  solapamiento entre test_node (debe ser 0): {overlap}")

# patologias raras sin positivos en algun nodo (caveat para el analisis)
print("  clases con 0 positivos en algun test_node (AUC sera None ahi):")
for i, pat in enumerate(PATHOLOGIES):
    faltan = [n for n in NODES if prof[n][0][i] == 0]
    if faltan:
        print(f"    {pat}: {faltan}")

# ----------------------------- Escritura aditiva -----------------------------
manifest["_meta"]["test_split"] = {
    "seed": SEED, "p_home": P_HOME,
    "sizes": {f"test_{n}": prof[n][1] for n in NODES},
    "nf_pct": {f"test_{n}": round(100*prof[n][2]/max(prof[n][1],1), 1) for n in NODES},
    "note": "test global ruteado por nodo con el mismo proceso que los shards de train (P_HOME estocastico)",
}
for n in NODES:
    manifest[f"test_{n}"] = sorted(assign[n])

# backup antes de escribir (precaucion; es aditivo, no regenera train)
Path(str(MANIFEST) + ".bak").write_text(json.dumps({k: manifest[k] for k in manifest if not k.startswith("test_")}, indent=2)) \
    if not Path(str(MANIFEST) + ".bak").exists() else None
with open(MANIFEST, "w") as f:
    json.dump(manifest, f, indent=2)
print(f"\nManifest actualizado (aditivo): claves test_node_1/2/3 agregadas en {MANIFEST}")
