# -*- coding: utf-8 -*-
"""Modifica 13: C-LR e C-CNN0 su R+G4CL, R+G4CLK, R+COPIE con le impostazioni di addestra_sf_locale.py (modifica 12):
  C-LR    StandardScaler + LogisticRegression(C=0.3, max_iter=4000, class_weight="balanced"), una corsa
  C-CNN0  cls_cnn.train(Xn, y, epochs=22, seed) sui ritagli normalizzati sullo sfondo della propria immagine, 3 seed
Dati = capsule reali (train.npz del 5/11) + capsule di sint13.npz (R+G4CL, R+G4CLK) oppure, per R+COPIE, le capsule reali
ripetute secondo dataset_13.json.
Uso: python addestra_13_locale.py --reali train.npz --sint sint13.npz --dataset dataset_13.json --pezzi <pezzi> --out modelli_13"""
import argparse, json, sys, time
from pathlib import Path
import numpy as np

ap = argparse.ArgumentParser()
ap.add_argument("--reali", required=True); ap.add_argument("--sint", required=True); ap.add_argument("--dataset", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--pezzi", required=True); ap.add_argument("--solo", default="")
ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
sys.path.insert(0, a.pezzi)
R = np.load(a.reali); Sn = np.load(a.sint); DS = json.loads(Path(a.dataset).read_text()); OUT = Path(a.out)
assert len(R["y"]) == 1360
pos = {c: i for i, c in enumerate(R["ids"])}


def dati(nome):
    if nome == "R+COPIE":
        k = np.array([pos[c] for c in DS[nome]["copie_capsule_id"]])
        return tuple(np.concatenate([R[f], R[f][k]]) for f in ("X", "crops", "bgs", "y"))
    m = np.isin(Sn["immagine"], DS[nome])
    return tuple(np.concatenate([R[f], Sn[f][m]]) for f in ("X", "crops", "bgs", "y"))


if a.solo in ("", "clr"):
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    for nome in DS:
        X, _, _, y = dati(nome)
        cls = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=4000, class_weight="balanced")).fit(X, y)
        d = OUT / nome.replace("+", "_"); d.mkdir(parents=True, exist_ok=True); joblib.dump(cls, d / "C-LR.joblib")
        print(f"C-LR {nome}: {len(y)} capsule {np.bincount(y, minlength=3).tolist()}", flush=True)
if a.solo in ("", "ccnn0"):
    import torch, cls_cnn
    torch.set_num_threads(a.threads)
    for nome in DS:
        _, crops, bgs, y = dati(nome)
        Xn = np.stack([cls_cnn.normalize(c, b) for c, b in zip(crops, bgs)])
        d = OUT / nome.replace("+", "_"); d.mkdir(parents=True, exist_ok=True)
        for seed in range(3):
            if (d / f"C-CNN0__s{seed}.pt").exists():
                continue
            t0 = time.time(); net = cls_cnn.train(Xn, y, epochs=22, seed=seed)
            torch.save(net.state_dict(), d / f"C-CNN0__s{seed}.pt")
            print(f"C-CNN0 {nome} seed {seed}: {len(y)} capsule, {(time.time() - t0) / 60:.1f} min", flush=True)
print("fatto")
