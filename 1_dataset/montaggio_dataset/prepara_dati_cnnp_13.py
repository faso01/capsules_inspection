# -*- coding: utf-8 -*-
"""Modifica 13: cartella di addestramento di C-CNNp = i 1360 ritagli reali (reali224/ della modifica 12) + i ritagli del
dataset: per R+G4CL e R+G4CLK quelli di pool224/ (ritagli_13.py), per R+COPIE i ritagli reali ripetuti (dataset_13.json),
come collegamenti con nome <capsule_id>__copia<k>.jpg. Struttura train/<stato>/ come prepara_dati_cnnp.py.
Uso: python prepara_dati_cnnp_13.py --dataset R+G4CL --reali reali224 --pool pool224 --json dataset_13.json --out dati/R_G4CL"""
import argparse, json, os
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser()
for k in ("dataset", "reali", "pool", "json", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
DS = json.loads(Path(a.json).read_text()); out = Path(a.out).resolve(); RE, PO = Path(a.reali), Path(a.pool)
stato_reale = {p.stem: s for s in ("buona", "rotta_tagliata", "vuota") for p in (RE / s).glob("*.jpg")}
n = {}
for s in ("buona", "rotta_tagliata", "vuota"):
    t = out / "train" / s; t.mkdir(parents=True, exist_ok=True)
    for p in (RE / s).glob("*.jpg"):
        if not (t / p.name).exists():
            os.symlink(p.resolve(), t / p.name)
if a.dataset == "R+COPIE":
    k = Counter()
    for c in DS["R+COPIE"]["copie_capsule_id"]:
        k[c] += 1; s = stato_reale[c]; dst = out / "train" / s / f"{c}__copia{k[c]}.jpg"
        if not dst.exists():
            os.symlink((RE / s / f"{c}.jpg").resolve(), dst)
else:
    imm = set(DS[a.dataset])
    for s in ("buona", "rotta_tagliata", "vuota"):
        for p in (PO / s).glob("*.jpg"):
            if p.stem.rsplit("__c", 1)[0] in imm and not (out / "train" / s / p.name).exists():
                os.symlink(p.resolve(), out / "train" / s / p.name)
for s in ("buona", "rotta_tagliata", "vuota"):
    n[s] = len(list((out / "train" / s).glob("*.jpg")))
print(a.dataset, n, "totale", sum(n.values()))
