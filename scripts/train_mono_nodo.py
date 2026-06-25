#!/usr/bin/env python3
"""
Entrena un modelo MONO-NODO por cada shard, para la evaluacion cruzada de OE4 (P2:
costo del aislamiento). Cada modelo ve SOLO los datos de su nodo -> mide cuanto cae
fuera de su distribucion vs el federado (que ve los tres).

Receta IDENTICA al baseline federado (unica diferencia = aislamiento, no la receta):
  build_model(pretrained=True) ResNet-18 GroupNorm 1-canal | Adam LR=1e-3 cosine |
  pos_weight=n_neg/n_pos capado a 10 | BCEWithLogitsLoss | AMP | seed 42 |
  normalizacion por defecto del dataset (0.449/0.226).

Computo comparable: 30 epocas sobre el shard propio = 30 rondas x 1 epoca local del
federado (mismo numero de pasadas por los datos del nodo).

num_workers=0: en WSL los workers del DataLoader hacen deadlock (visto esta sesion);
cache_images compensa la velocidad. Salida: modelo_solo_<node>_seed42.pth + .meta.json.
"""
import sys, os, time, math, json, argparse
import numpy as np, torch, torch.nn as nn
from torch.utils.data import DataLoader
from torch import amp

sys.path.insert(0, "/home/juan/tfg")
from src.common.dataset import ChestXrayDataset, PATHOLOGIES
from src.common.model import build_model
from src.common.seed import set_seeds
import src.common.config as cfg

ap = argparse.ArgumentParser()
ap.add_argument("--nodes", default="node_1,node_2,node_3")
ap.add_argument("--epochs", type=int, default=30)
ap.add_argument("--out-dir", default="/home/juan/tfg/outputs")
args = ap.parse_args()

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
assert dev.type == "cuda", "sin CUDA (build CPU silenciosa?)"
ARQ = "ResNet-18 (GroupNorm, 1 canal, 14 salidas)"

def pos_weight_of(ds):
    pos = np.zeros(len(PATHOLOGIES))
    for fn in ds.filenames:
        pos += np.asarray(ds.labels[fn])
    n = len(ds.filenames); neg = n - pos
    pw = np.clip(np.where(pos > 0, neg / np.maximum(pos, 1.0), 1.0), 1.0, cfg.POS_WEIGHT_CAP)
    return torch.tensor(pw, dtype=torch.float32)

def cosine_lr(ep, total):
    lr_min = cfg.LR * 0.05
    t = min(max(ep, 0), total)
    return lr_min + (cfg.LR - lr_min) * 0.5 * (1 + math.cos(math.pi * t / total))

for node in args.nodes.split(","):
    node = node.strip()
    set_seeds(cfg.SEED)  # re-sembrar antes de cada modelo: arranque identico
    print(f"\n===== MONO-NODO {node} | epochs={args.epochs} | seed={cfg.SEED} =====", flush=True)
    t0 = time.time()
    ds = ChestXrayDataset(node, cache_images=True)  # transform default = receta baseline
    loader = DataLoader(ds, batch_size=cfg.BATCH_SIZE, shuffle=True, num_workers=0, pin_memory=True)
    pw = pos_weight_of(ds).to(dev)
    print(f"{node}: {len(ds)} imgs | pos_weight[min,max]=[{pw.min():.1f},{pw.max():.1f}] | carga {time.time()-t0:.0f}s", flush=True)

    model = build_model(pretrained=cfg.PRETRAINED).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=cfg.LR)
    crit = nn.BCEWithLogitsLoss(pos_weight=pw)
    scaler = amp.GradScaler("cuda", enabled=cfg.AMP)

    torch.cuda.reset_peak_memory_stats()
    tr0 = time.time()
    model.train()
    for ep in range(args.epochs):
        lr = cosine_lr(ep, args.epochs)
        for g in opt.param_groups:
            g["lr"] = lr
        te0 = time.time(); tot = 0.0; nb = 0
        for imgs, labels in loader:
            imgs, labels = imgs.to(dev), labels.to(dev)
            opt.zero_grad()
            with amp.autocast("cuda", enabled=cfg.AMP):
                loss = crit(model(imgs), labels)
            scaler.scale(loss).backward()
            scaler.step(opt); scaler.update()
            tot += loss.item(); nb += 1
        if ep == 0 or (ep + 1) % 5 == 0 or ep == args.epochs - 1:
            print(f"  {node} epoch {ep+1}/{args.epochs} loss={tot/nb:.4f} lr={lr:.2e} t={time.time()-te0:.0f}s", flush=True)
    train_time = time.time() - tr0
    peak = torch.cuda.max_memory_allocated() / 1e9

    out_pth = os.path.join(args.out_dir, f"modelo_solo_{node}_seed{cfg.SEED}.pth")
    torch.save(model.state_dict(), out_pth)
    n_params = sum(p.numel() for p in model.parameters())
    meta = {
        "condicion": f"mono-nodo {node}", "train_node": node, "seed": cfg.SEED,
        "arquitectura": ARQ, "num_parametros": n_params, "epochs": args.epochs,
        "receta": cfg.training_hyperparams(), "normalizacion": "0.449/0.226 (baseline)",
        "train_imgs": len(ds), "train_time_s": round(train_time, 1), "vram_pico_gb": round(peak, 2),
        "weights_path": out_pth,
    }
    with open(os.path.join(args.out_dir, f"modelo_solo_{node}_seed{cfg.SEED}.meta.json"), "w") as f:
        json.dump(meta, f, indent=2, ensure_ascii=False)
    print(f"  GUARDADO {out_pth} | {n_params:,} params | t_train={train_time:.0f}s | VRAM={peak:.2f}GB", flush=True)

print("\n===== los 3 mono-nodo entrenados =====", flush=True)
