#!/usr/bin/env python3
"""
Calcula el noise_multiplier (sigma) FIJO para el federado-DP, tal que el cliente
PEOR CASO alcance el presupuesto epsilon en el numero de rondas previsto.

Lee los tamanos de shard del manifest. Imprime sigma (para TFG_DP_SIGMA) y la
trayectoria de epsilon por ronda de cada cliente (max = epsilon del sistema).
"""
import sys, json, argparse
from pathlib import Path
sys.path.insert(0, "/home/juan/tfg")
from src.common.dp import cumulative_epsilon, compute_sigma, steps_por_epoca

ap = argparse.ArgumentParser()
ap.add_argument("--budget", type=float, default=8.0)
ap.add_argument("--delta", type=float, default=1e-5)
ap.add_argument("--rounds", type=int, default=30)
ap.add_argument("--batch", type=int, default=64)
ap.add_argument("--val-split", type=float, default=0.0,
                help="fraccion de val que el cliente reserva (el train DP es el resto)")
args = ap.parse_args()

meta = json.loads(Path("/home/juan/tfg/data/manifest.json").read_text())["_meta"]
sizes = {n: int(sz * (1 - args.val_split)) for n, sz in meta["sizes"].items()}  # tamano de TRAIN real
print(f"shards train (val_split={args.val_split}): {sizes} | budget={args.budget} "
      f"delta={args.delta} rounds={args.rounds} batch={args.batch}\n")

# sample_rate y pasos/ronda por cliente
info = {}
for n, sz in sizes.items():
    q = args.batch / sz
    spr = steps_por_epoca(sz, args.batch)  # LOCAL_EPOCHS=1 -> pasos por ronda
    info[n] = {"n": sz, "q": q, "steps_round": spr, "T_total": spr * args.rounds}

# El peor caso (mayor epsilon a sigma fijo) no es obvio (mas q vs mas pasos).
# Busqueda binaria de sigma tal que max_cliente epsilon(rounds) = budget.
def max_eps(sigma):
    return max(cumulative_epsilon(sigma, info[n]["q"], info[n]["T_total"], args.delta) for n in info)

lo, hi = 0.3, 10.0
for _ in range(40):
    mid = (lo + hi) / 2
    if max_eps(mid) > args.budget:
        lo = mid
    else:
        hi = mid
sigma = hi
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
