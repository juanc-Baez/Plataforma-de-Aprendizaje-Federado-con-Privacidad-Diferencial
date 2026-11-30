"""
Agrega el shard de datos de un NODO NUEVO al manifest, sin tocar los existentes.

Los shards de node_1..3, el test global y los test por nodo quedan IDENTICOS: los
resultados ya reportados siguen siendo reproducibles. El shard nuevo se arma con
pacientes del train/val oficial de NIH que NO estan en ningun shard ni en el test
(disjuntos por paciente: ningun paciente aparece en dos nodos).

Perfil: muestra aleatoria (con semilla) de esos pacientes -> distribucion cercana a
la global del dataset (a diferencia de node_1..3, que son non-IID por diseño).

Uso:
    python scripts/agregar_shard.py node_4                 # 5000 imagenes (default)
    python scripts/agregar_shard.py node_4 --imagenes 3500
    python scripts/agregar_shard.py node_4 --quitar        # revierte (saca el shard)

Tamaño: el sigma de DP se calcula para el nodo PEOR CASO (el shard mas chico). Con
>= 3333 imagenes (tamaño de node_2) el nodo nuevo no cambia el sigma de las corridas
de 3 nodos ya reportadas aunque se lo incluya.
"""
import argparse
import csv
import json
import random
import re
import sys
from collections import defaultdict
from pathlib import Path

DATA = Path(__file__).resolve().parents[1] / "data"
MANIFEST = DATA / "manifest.json"


def paciente(fn: str) -> str:
    return fn.split("_")[0]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("node_id")
    ap.add_argument("--imagenes", type=int, default=5000)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--quitar", action="store_true", help="Saca el shard del manifest")
    args = ap.parse_args()

    nid = args.node_id
    if not re.fullmatch(r"node_\d+", nid):
        sys.exit(f"node_id invalido '{nid}': debe ser node_<numero> (p.ej. node_4).")
    manifest = json.loads(MANIFEST.read_text())
    meta = manifest["_meta"]

    if args.quitar:
        if nid not in manifest:
            sys.exit(f"{nid} no tiene shard en el manifest.")
        if nid in meta["params"]["node_ratios"]:
            sys.exit(f"{nid} es un nodo de la particion original: no se quita.")
        del manifest[nid]
        for k in ("sizes", "nf_pct", "prevalence_pct"):
            meta[k].pop(nid, None)
        meta.get("nodos_agregados", {}).pop(nid, None)
        if not meta.get("nodos_agregados"):
            meta.pop("nodos_agregados", None)
        MANIFEST.write_text(json.dumps(manifest, indent=2))
        print(f"Shard de {nid} quitado del manifest.")
        return

    if nid in manifest:
        sys.exit(f"{nid} ya tiene shard en el manifest.")

    # Pacientes ya usados: cualquier shard/test del manifest + todo el test oficial.
    usados = {paciente(fn) for k, v in manifest.items() if k != "_meta" for fn in v}
    usados |= {paciente(l.strip()) for l in (DATA / "test_list_NIH.txt").open() if l.strip()}

    por_paciente = defaultdict(list)
    for l in (DATA / "train_val_list_NIH.txt").open():
        fn = l.strip()
        if fn and paciente(fn) not in usados:
            por_paciente[paciente(fn)].append(fn)

    rng = random.Random(f"{args.seed}-{nid}")      # determinista por (seed, nodo)
    pacientes = sorted(por_paciente)
    rng.shuffle(pacientes)
    shard = []
    for p in pacientes:
        if len(shard) >= args.imagenes:
            break
        shard.extend(sorted(por_paciente[p]))
    if len(shard) < args.imagenes:
        sys.exit(f"Solo hay {len(shard)} imagenes libres; pedi menos.")

    # Perfil del shard (mismas metricas que partition.py) para el _meta.
    etiquetas = {}
    with (DATA / "Data_Entry_2017.csv").open() as f:
        for row in csv.DictReader(f):
            etiquetas[row["Image Index"]] = row["Finding Labels"].split("|")
    pats = meta["pathologies"]
    n = len(shard)
    nf = sum(1 for fn in shard if etiquetas[fn] == ["No Finding"])

    manifest[nid] = shard
    meta["sizes"][nid] = n
    meta["nf_pct"][nid] = round(100 * nf / n, 1)
    meta["prevalence_pct"][nid] = {
        p: round(100 * sum(1 for fn in shard if p in etiquetas[fn]) / n, 2) for p in pats}
    meta.setdefault("nodos_agregados", {})[nid] = {
        "imagenes": n, "pacientes": len({paciente(fn) for fn in shard}), "seed": args.seed,
        "origen": "pacientes de train_val_list_NIH no usados por ningun shard ni test",
    }
    MANIFEST.write_text(json.dumps(manifest, indent=2))
    print(f"Shard de {nid}: {n} imagenes de {meta['nodos_agregados'][nid]['pacientes']} "
          f"pacientes nuevos | No Finding {meta['nf_pct'][nid]}%")


if __name__ == "__main__":
    main()
