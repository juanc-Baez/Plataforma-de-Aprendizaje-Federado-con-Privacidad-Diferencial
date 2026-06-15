#!/usr/bin/env python3
"""
Particion non-IID por paciente del NIH ChestX-ray14 para el TFG.

Construye 3 nodos con SESGO DE ETIQUETA CONTROLADO (label-distribution skew, estandar
en FL para testear heterogeneidad): las mismas 14 patologias en todos los nodos, con
distintas prevalencias. La variacion es SINTETICA -- ChestX-ray14 es de una sola
institucion (NIH Clinical Center), no hay variacion inter-hospital real en estos datos.
Las etiquetas general/cardiotoracico/oncologico son ANALOGIAS ILUSTRATIVAS del tipo de
variacion, no un modelo empirico de hospitales reales.
Respeta:
  - split oficial paciente-disjunto (test global, no se particiona)
  - cero fuga: cada paciente va a un solo nodo
  - cap de No Finding por nodo (balance positivo/negativo sano)
  - multi-label: la "patologia dominante" se usa SOLO para rutear pacientes,
    NUNCA como target de entrenamiento. El entrenamiento usa el vector de 14
    etiquetas (multi-hot) directamente del CSV.

Imprime la prevalencia de las 14 patologias por nodo y la divergencia de
Jensen-Shannon entre nodos como medida cuantitativa de la heterogeneidad.
"""
import csv, json, random, math, os
from collections import defaultdict, Counter
from pathlib import Path

# ----------------------------- Config -----------------------------
DATA_DIR      = Path(os.environ.get("TFG_DATA_DIR", str(Path.home() / "tfg" / "data")))
CSV_PATH      = DATA_DIR / "Data_Entry_2017.csv"
TRAINVAL_LIST = DATA_DIR / "train_val_list_NIH.txt"
TEST_LIST     = DATA_DIR / "test_list_NIH.txt"
MANIFEST_OUT  = DATA_DIR / "manifest.json"
# (TOTAL_TRAIN / NF_RATIO / P_HOME aceptan override por env: TFG_TOTAL, TFG_NF, TFG_PHOME)

TOTAL_TRAIN = int(os.environ.get("TFG_TOTAL", 20000))
NODE_RATIOS = {"node_1": 0.50, "node_2": 1/6, "node_3": 1/3}  # 3:1:2
NF_RATIO    = float(os.environ.get("TFG_NF", 0.45))
# P_HOME=0.65: sesgo de etiqueta LEVE pero medible. Mantiene el ranking de tasas base
# (Infiltration sigue siendo #1 en los 3 nodos) y solo ENRIQUECE la especialidad relativa
# de cada nodo (p.ej. node_3 Nodule ~12% vs ~7% en los otros) -> realista para hospitales
# generales con poblaciones distintas. Subir a 0.85 INVIERTE el ranking en node_3 (Nodule
# pasa a #1) = "centro especializado", mas artificial. Trade-off: mas P_HOME = mas
# heterogeneidad (JS mas alta) pero menos realismo. La etiqueta y el sesgo deben ser coherentes.
P_HOME      = float(os.environ.get("TFG_PHOME", 0.65))
SEED        = 42

PATHOLOGIES = ["Atelectasis","Cardiomegaly","Effusion","Infiltration","Mass","Nodule",
               "Pneumonia","Pneumothorax","Consolidation","Edema","Emphysema","Fibrosis",
               "Pleural_Thickening","Hernia"]

# Perfil de especialidad: cada patologia tiene un nodo "hogar".
# Disenado para REPARTIR las patologias frecuentes entre nodos (Infiltration -> node_1)
# y dar tres perfiles clinicos coherentes y defendibles.
HOME_NODE = {
    # node_1: enfermedad de espacio aereo / infeccion (hospital general grande)
    "Infiltration":"node_1","Consolidation":"node_1","Pneumonia":"node_1","Edema":"node_1",
    # node_2: cardiotoracico / pleural
    "Cardiomegaly":"node_2","Effusion":"node_2","Atelectasis":"node_2","Pleural_Thickening":"node_2",
    # node_3: oncologico / nodular / estructural
    "Mass":"node_3","Nodule":"node_3","Fibrosis":"node_3","Emphysema":"node_3",
    "Pneumothorax":"node_3","Hernia":"node_3",
}
NODES = list(NODE_RATIOS)

# ----------------------------- Carga -----------------------------
random.seed(SEED)

def load_list(p):
    return set(l.strip() for l in open(p) if l.strip())

trainval = load_list(TRAINVAL_LIST)
testset  = load_list(TEST_LIST)

img_labels  = {}   # filename -> set(patologias)  (set vacio == No Finding)
img_patient = {}   # filename -> patient id
with open(CSV_PATH, newline="") as f:
    for row in csv.DictReader(f):
        fn  = row["Image Index"]
        img_patient[fn] = row["Patient ID"]
        img_labels[fn]  = set(l for l in row["Finding Labels"].split("|")
                              if l and l != "No Finding")

# agrupar imagenes del pool train_val por paciente
patient_imgs = defaultdict(list)
for fn in trainval:
    if fn in img_patient:
        patient_imgs[img_patient[fn]].append(fn)

# clasificar pacientes: NF-only vs patologico (con patologia dominante)
nf_patients, path_patients = [], []
for pid, imgs in patient_imgs.items():
    counts = Counter(lab for fn in imgs for lab in img_labels[fn])
    if not counts:
        nf_patients.append((pid, imgs))
    else:
        dominant = max(PATHOLOGIES, key=lambda p: (counts.get(p, 0), -PATHOLOGIES.index(p)))
        path_patients.append((pid, imgs, dominant))

random.shuffle(nf_patients); random.shuffle(path_patients)

# --------------------- Ruteo (skew) + subsample por tamano ---------------------
node_target = {n: int(round(TOTAL_TRAIN * r)) for n, r in NODE_RATIOS.items()}

# 1) rutear TODOS los pacientes patologicos por especialidad (sin tope -> skew puro)
pool = {n: {"path": [], "nf": []} for n in NODES}
for pid, imgs, dominant in path_patients:
    home = HOME_NODE[dominant]
    weights = [P_HOME if n == home else (1 - P_HOME) / (len(NODES) - 1) for n in NODES]
    pool[random.choices(NODES, weights=weights, k=1)[0]]["path"].append((pid, imgs))

# 2) rutear NF-only de forma pareja (ponderada por tamano objetivo)
nf_w = [NODE_RATIOS[n] for n in NODES]
for pid, imgs in nf_patients:
    pool[random.choices(NODES, weights=nf_w, k=1)[0]]["nf"].append((pid, imgs))

# 3) subsamplear cada nodo a su tamano y NF% objetivo, conservando el skew.
#    CLAVE: los pacientes patologicos arrastran placas normales (No Finding).
#    Esas imagenes incidentales se cuentan contra el cupo de NF para no inflar
#    ni el total ni el %NF (bug corregido: antes el NF entraba dos veces).
assign = {n: [] for n in NODES}
for n in NODES:
    random.shuffle(pool[n]["path"]); random.shuffle(pool[n]["nf"])
    target_total = node_target[n]
    target_nf    = int(round(NF_RATIO * target_total))
    target_path  = target_total - target_nf
    nf_count = path_count = 0
    for pid, imgs in pool[n]["path"]:          # patologicos hasta llenar imagenes con hallazgo
        if path_count >= target_path: break
        assign[n].extend(imgs)
        for fn in imgs:
            if img_labels[fn]: path_count += 1
            else:              nf_count   += 1   # NF incidental, contada
    for pid, imgs in pool[n]["nf"]:            # NF-only solo para completar el cupo restante
        if nf_count >= target_nf: break
        assign[n].extend(imgs); nf_count += len(imgs)

# ----------------------------- Medicion -----------------------------
def profile(filenames):
    c = Counter(); n_nf = 0
    for fn in filenames:
        labs = img_labels[fn]
        if not labs: n_nf += 1
        for lab in labs: c[lab] += 1
    counts = [c.get(p, 0) for p in PATHOLOGIES]
    return counts, len(filenames), n_nf

def to_dist(counts):
    s = sum(counts)
    return [x / s for x in counts] if s else [0.0] * len(counts)

def js(p, q):
    m = [(a + b) / 2 for a, b in zip(p, q)]
    kl = lambda a, b: sum(ai * math.log2(ai / bi) for ai, bi in zip(a, b) if ai > 0 and bi > 0)
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)

prof, dist = {}, {}
print(f"\nParametros: total={TOTAL_TRAIN}, nf_ratio={NF_RATIO}, p_home={P_HOME}, seed={SEED}")
print(f"Pacientes train: {len(patient_imgs)} (patologicos {len(path_patients)}, "
      f"No Finding {len(nf_patients)}) | test: {len(testset)}\n")
print(f"{'':22}" + "".join(f"{n:>10}" for n in NODES))
for n in NODES:
    counts, n_img, n_nf = profile(assign[n]); prof[n] = (n_img, n_nf); dist[n] = to_dist(counts)
print(f"{'imagenes':22}" + "".join(f"{prof[n][0]:>10}" for n in NODES))
print(f"{'% No Finding':22}" + "".join(f"{100*prof[n][1]/max(prof[n][0],1):>9.1f}%" for n in NODES))
print("-" * (22 + 10 * len(NODES)))
for i, pat in enumerate(PATHOLOGIES):
    row = "".join(f"{100*dist[n][i]:>9.1f}%" for n in NODES)
    print(f"{pat:22}{row}")
print("-" * (22 + 10 * len(NODES)))
print("Divergencia Jensen-Shannon (0=identicas, 1=maxima):")
pairs = [("node_1","node_2"),("node_1","node_3"),("node_2","node_3")]
js_vals = []
for a, b in pairs:
    v = js(dist[a], dist[b]); js_vals.append(v)
    print(f"  JS({a}, {b}) = {v:.3f}")
print(f"  JS media = {sum(js_vals)/len(js_vals):.3f}")

# ----------------------------- Integridad -----------------------------
# verificar particion paciente-disjunta (cada paciente en un solo nodo)
node_of_patient = {}
conflict = 0
for n in NODES:
    for fn in assign[n]:
        pid = img_patient[fn]
        if pid in node_of_patient and node_of_patient[pid] != n:
            conflict += 1
        node_of_patient[pid] = n
# verificar que ningun nodo pisa el test global
overlap_test = sum(1 for n in NODES for fn in assign[n] if fn in testset)
total_train = sum(len(assign[n]) for n in NODES)
print("\nIntegridad:")
print(f"  pacientes en >1 nodo (debe ser 0): {conflict}")
print(f"  imagenes de train que estan en test (debe ser 0): {overlap_test}")
print(f"  total train asignado: {total_train} | test global: {len(testset)}")

# ----------------------------- Manifiesto -----------------------------
manifest = {
    "_meta": {
        "params": {"total_train": TOTAL_TRAIN, "nf_ratio": NF_RATIO,
                   "p_home": P_HOME, "seed": SEED, "node_ratios": NODE_RATIOS},
        "home_node": HOME_NODE,
        "pathologies": PATHOLOGIES,
        "sizes": {n: len(assign[n]) for n in NODES},
        "nf_pct": {n: round(100*prof[n][1]/max(prof[n][0],1), 1) for n in NODES},
        "prevalence_pct": {n: {PATHOLOGIES[i]: round(100*dist[n][i], 2)
                               for i in range(len(PATHOLOGIES))} for n in NODES},
        "js_divergence": {f"{a}|{b}": round(js(dist[a], dist[b]), 3) for a, b in pairs},
        "js_mean": round(sum(js_vals)/len(js_vals), 3),
        "patient_disjoint_ok": conflict == 0,
        "test_overlap": overlap_test,
    },
    "test": sorted(testset),
    **{n: sorted(assign[n]) for n in NODES},
}
MANIFEST_OUT.parent.mkdir(parents=True, exist_ok=True)
with open(MANIFEST_OUT, "w") as f:
    json.dump(manifest, f, indent=2)
print(f"\nManifiesto guardado en {MANIFEST_OUT}")
print("Siguiente: git add data/manifest.json scripts/partition.py && git commit")
