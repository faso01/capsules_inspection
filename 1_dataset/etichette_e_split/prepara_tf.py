# -*- coding: utf-8 -*-
"""Dataset del test fisso per YOLO (5/11/2026). Usa make_detect_dataset.py della corsa finale (foto raddrizzate,
etichette YOLO) sul capsule_master.csv del test fisso, poi crea la prova folds/test_fisso:
  train.txt          le 103 foto delle 8 sessioni di addestramento
  test_interno.txt   le 61 foto delle 5 sessioni di test (NON usate in addestramento ne' per scegliere nulla)
  data.yaml          train = train.txt; val = train.txt (solo per far partire Ultralytics: il protocollo vieta di
                     puntare la validazione al test; l'addestramento gira con val=False e si usa last.pt)
Si ferma se le foto o le capsule non tornano con split.csv.
Uso: python3 prepara_tf.py --foto /scratch.hpc/$USER/diff_exp/corsa_v2/dati/foto --work /scratch.hpc/$USER/tf/work"""
import argparse, subprocess, sys
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--foto", required=True); ap.add_argument("--work", required=True)
a = ap.parse_args()
Q = Path(__file__).resolve().parent
work = Path(a.work).resolve(); data = work / "det_tf"
F = Path(a.foto)
if not (data / "index.csv").exists():
    cmd = [sys.executable, str(Q / "make_detect_dataset.py"), "--csv", str(Q / "capsule_master.csv"), "--out", str(data)]
    for d in ("verde", "bianco_20261013", "bianco_20261014", "bianco_20261015"):
        cmd += ["--raw-dir", str(F / d)]
    subprocess.run(cmd, check=True, cwd=Q)
split = pd.read_csv(Q / "split.csv")
idx = pd.read_csv(data / "index.csv")
d = data / "folds" / "test_fisso"; d.mkdir(parents=True, exist_ok=True)
liste = {}
for ins, nome in (("addestramento", "train"), ("test_interno", "test_interno")):
    s = split[split["insieme"] == ins]
    foto = sorted(s["foto"])
    mancano = [f for f in foto if not (data / "images" / f"{f}.jpg").exists()]
    if mancano:
        raise SystemExit(f"foto mancanti nel dataset: {mancano[:5]}")
    sub = idx[idx["image_id"].isin(foto)]
    attese = (int(s["buone"].sum()), int(s["rotte"].sum()), int(s["vuote"].sum()))
    trovate = (int(sub["buona"].sum()), int(sub["rotta_tagliata"].sum()), int(sub["vuota"].sum()))
    if attese != trovate:
        raise SystemExit(f"{ins}: capsule (buone, rotte, vuote) attese {attese}, trovate {trovate}")
    (d / f"{nome}.txt").write_text("\n".join(str(data / "images" / f"{f}.jpg") for f in foto) + "\n")
    liste[nome] = set(foto)
    print(f"{ins}: {len(foto)} foto, capsule (buone, rotte, vuote) = {trovate}")
assert not (liste["train"] & liste["test_interno"]), "foto sia in addestramento sia nel test"
names = "\n".join(f"  {i}: {c}" for i, c in enumerate(["buona", "rotta_tagliata", "vuota"]))
(d / "data.yaml").write_text(f"path: {data}\ntrain: {d / 'train.txt'}\nval: {d / 'train.txt'}\nnames:\n{names}\n")
print(f"Prova test_fisso pronta in {d}")
