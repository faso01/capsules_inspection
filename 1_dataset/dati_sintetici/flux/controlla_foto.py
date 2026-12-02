# -*- coding: utf-8 -*-
"""Prima di mettere in coda: controlla che su giano ci siano tutte le foto del piano e che siano identiche a quelle
registrate nel test fisso (impronte SHA-256 di split.csv). Pochi secondi, sul nodo di accesso.
Uso: python3 controlla_foto.py --foto-dir /scratch.hpc/$USER/diff_exp/corsa_v2/dati/foto"""
import argparse, hashlib
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--foto-dir", required=True); a = ap.parse_args()
Q = Path(__file__).resolve().parent
piano = pd.read_csv(Q / "piano.csv"); split = pd.read_csv(Q / "split.csv")
h = dict(zip(split["foto"], split["sha256"]))
SOTTO = {"bianco_20261013": "bianco_20261013", "bianco_20261014": "bianco_20261014", "bianco_20261015": "bianco_20261015"}
mancano, diverse = [], []
for foto, sess in piano[["foto", "sessione"]].drop_duplicates().itertuples(index=False):
    p = Path(a.foto_dir) / SOTTO.get(sess, "verde") / f"{foto}.jpg"
    if not p.exists():
        mancano.append(str(p)); continue
    if hashlib.sha256(p.read_bytes()).hexdigest() != h[foto]:
        diverse.append(str(p))
n = piano["foto"].nunique()
if mancano or diverse:
    print("MANCANO:", *mancano[:10], sep="\n  ") if mancano else None
    print("DIVERSE:", *diverse[:10], sep="\n  ") if diverse else None
    raise SystemExit(f"{len(mancano)} foto mancanti e {len(diverse)} diverse su {n}: non mettere in coda, scrivimi")
print(f"OK: tutte le {n} foto del piano ci sono e sono identiche a quelle del test fisso")
