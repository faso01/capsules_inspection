# -*- coding: utf-8 -*-
"""Seconda fase (modifica 12): cartella di addestramento di C-CNNp per un dataset = i 1360 ritagli reali (reali224/)
+ i ritagli delle capsule delle immagini sintetiche del dataset (pool224/, elenco in dataset.json), come collegamenti.
Struttura train/<stato>/ come pezzi_tf.py ritagli224 (la cartella val la crea addestra_cls.py: e' la stessa di train).
Uso: python3 prepara_dati_cnnp.py --dataset R+FLUX --out dati/R_FLUX"""
import argparse, json, os
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
Q = Path(__file__).resolve().parent; out = Path(a.out).resolve()
immagini = set() if a.dataset == "R" else set(json.loads((Q / "dataset.json").read_text())[a.dataset])
n = {}
for s in ("buona", "rotta_tagliata", "vuota"):
    t = out / "train" / s; t.mkdir(parents=True, exist_ok=True)
    for p in list((Q / "reali224" / s).glob("*.jpg")) + [p for p in (Q / "pool224" / s).glob("*.jpg") if p.stem.rsplit("__c", 1)[0] in immagini]:
        dst = t / p.name
        if not dst.exists():
            os.symlink(p.resolve(), dst)
    n[s] = len(list(t.glob("*.jpg")))
print(a.dataset, n, "totale", sum(n.values()))
