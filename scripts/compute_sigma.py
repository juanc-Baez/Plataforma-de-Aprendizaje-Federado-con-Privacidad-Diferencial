#!/usr/bin/env python3
"""
Calcula sigma para una corrida con DP: el valor con el que el nodo que más gasta
llega al presupuesto ε en la última ronda. Es el mismo cálculo que hacen los nodos.

Lee los tamaños de los shards del manifest e imprime sigma (sirve para TFG_DP_SIGMA)
y cómo crece ε por ronda en cada nodo.
"""
import sys, json, argparse
from pathlib import Path
sys.path.insert(0, "/home/juan/tfg")
from src.common.dp import cumulative_epsilon, compute_sigma_federado, steps_por_epoca

ap = argparse.ArgumentParser()
ap.add_argument("--budget", type=float, default=8.0)
ap.add_argument("--delta", type=float, default=1e-5)
ap.add_argument("--rounds", type=int, default=30)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--val-split", type=float, default=0.0,
                help="fraccion de val que el cliente reserva (el train DP es el resto)")
args = ap.parse_args()

meta = json.loads(Path("/home/juan/tfg/data/manifest.json").read_text())["_meta"]
sizes = {n: int(sz * (1 - args.val_split)) for n, sz in meta["sizes"].items()}  # tamaño de train, sin la validación
print(f"shards train (val_split={args.val_split}): {sizes} | budget={args.budget} "
      f"delta={args.delta} rounds={args.rounds} batch={args.batch}\n")

# Tasa de muestreo y pasos por ronda de cada nodo.
info = {}
for n, sz in sizes.items():
    q = args.batch / sz
    spr = steps_por_epoca(sz, args.batch)  # con 1 época local, pasos por ronda
    info[n] = {"n": sz, "q": q, "steps_round": spr, "T_total": spr * args.rounds}

# No es obvio qué nodo gasta más (un shard chico tiene q más alto, uno grande hace
# más pasos), así que se busca sigma mirando el máximo. Misma función que el nodo.
sigma = compute_sigma_federado(sizes, args.budget, args.delta, args.rounds, args.batch)
print(f"==> sigma (noise_multiplier) = {sigma:.4f}\n")
print("epsilon por cliente al final (rondas={}):".format(args.rounds))
worst = None
for n in info:
    e = cumulative_epsilon(sigma, info[n]["q"], info[n]["T_total"], args.delta)
    print(f"  {n}: n={info[n]['n']:>6} q={info[n]['q']:.4f} pasos/ronda={info[n]['steps_round']:>4} -> eps_final={e:.3f}")
    if worst is None or e > cumulative_epsilon(sigma, info[worst]['q'], info[worst]['T_total'], args.delta):
        worst = n
print(f"\ncliente peor caso: {worst} (define el epsilon del sistema)")
print(f"\ntrayectoria epsilon del sistema (max sobre clientes) por ronda:")
for r in (1, 5, 10, 15, 20, 25, args.rounds):
    e = max(cumulative_epsilon(sigma, info[n]["q"], info[n]["steps_round"] * r, args.delta) for n in info)
    print(f"  ronda {r:>2}: eps = {e:.3f}")
print(f"\n>>> export TFG_DP_SIGMA={sigma:.4f}  (budget eps<={args.budget} en {args.rounds} rondas)")
