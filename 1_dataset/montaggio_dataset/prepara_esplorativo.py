# -*- coding: utf-8 -*-
"""Modifica 7: braccio esplorativo B. G4 classico completo (74 foto, tutte le 258 capsule rese rotte o vuote con difetti
veri incollati), senza appaiamento con FLUX (G4 FLUX e' fallito: 1 modifica tenuta su 258).
  R+G4CL     le 103 foto reali + le 74 foto G4 classiche
  R+COPIE74  le 103 foto reali + le stesse 74 foto originali copiate (controllo del numero di immagini)
Immagini ridotte a meta' come in prepara_bracci.py; nomi diversi da quelli dei bracci principali (__G4tutte__classico).
Scrive in <out>: immagini/, etichette/, bracci.json, per monta_bracci.py.
Uso: python prepara_esplorativo.py --classico <uscite classiche> --out bracci_esplorativo"""
import argparse, json
from pathlib import Path
import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser(); ap.add_argument("--classico", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
C, OUT = Path(a.classico) / "addestramento" / "G4", Path(a.out)
(OUT / "immagini").mkdir(parents=True, exist_ok=True); (OUT / "etichette").mkdir(exist_ok=True)
CL = {"buona": 0, "rotta_tagliata": 1, "vuota": 2}
st = pd.read_csv(C / "G4_stati.csv")
nomi, foto = [], []
for f, g in st.groupby("foto_originale"):
    n = f"{f}__G4tutte__classico"
    im = Image.open(C / "composte" / f"{f}__G4.jpg"); im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(OUT / "immagini" / f"{n}.jpg", quality=95)
    (OUT / "etichette" / f"{n}.txt").write_text("".join(f"{CL[r.stato]} {r.bbox_x:.6f} {r.bbox_y:.6f} {r.bbox_w:.6f} {r.bbox_h:.6f}\n" for r in g.itertuples()))
    nomi.append(n); foto.append(f)
bracci = {"R+G4CL": nomi, "R+COPIE74": [f"copia:{f}" for f in foto]}
(OUT / "bracci.json").write_text(json.dumps(bracci, indent=1))
s = st.groupby("stato").size().to_dict()
print(f"{len(nomi)} foto G4 classiche; capsule nelle foto G4: {s}; modificate: {int(st['modificata'].sum())}")
