# -*- coding: utf-8 -*-
"""Su giano: aggiunge le immagini sintetiche (cartella bracci/ di prepara_bracci.py) al dataset del test fisso e scrive
una lista di addestramento per ogni braccio: le 103 foto reali + le N immagini del braccio. Le copie di R+COPIE sono
collegamenti alla foto reale con un nome diverso (Ultralytics le tratta come immagini in piu') e la stessa etichetta.
Uso: python3 monta_bracci.py --bracci bracci --dati /scratch.hpc/$USER/tf/work/det_tf"""
import argparse, json, os, shutil
from collections import Counter
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--bracci", required=True); ap.add_argument("--dati", required=True)
a = ap.parse_args()
B, D = Path(a.bracci).resolve(), Path(a.dati).resolve()
d = D / "folds" / "test_fisso"
base = [l for l in (d / "train.txt").read_text().split() if l.strip()]
assert len(base) == 103, len(base)
for p in (B / "immagini").glob("*.jpg"):
    shutil.copy(p, D / "images" / p.name); shutil.copy(B / "etichette" / f"{p.stem}.txt", D / "labels" / f"{p.stem}.txt")
bracci = json.loads((B / "bracci.json").read_text())
quante = Counter()
for nome, extra in bracci.items():
    righe = list(base)
    for e in extra:
        if e.startswith("copia:"):
            f = e.split(":", 1)[1]; quante[f] += 1; n = f"{f}__copia{quante[f]}"
            dst = D / "images" / f"{n}.jpg"
            if not dst.exists():
                os.symlink(D / "images" / f"{f}.jpg", dst)
            shutil.copy(D / "labels" / f"{f}.txt", D / "labels" / f"{n}.txt")
            righe.append(str(dst))
        else:
            righe.append(str(D / "images" / f"{e}.jpg"))
    lista = d / f"train_{nome.replace('+', '_')}.txt"; lista.write_text("\n".join(righe) + "\n")
    print(f"{nome:16s} {len(righe)} immagini -> {lista}")
