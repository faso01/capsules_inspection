# -*- coding: utf-8 -*-
"""Seconda fase (modifica 12), su giano: lista di addestramento del braccio YOLO R+FLUX+CLASSICO+DF =
le 103 foto reali + le 210 immagini di R+FLUX+CLASSICO + le 74 foto di R+DF (387 righe).
Le immagini sono gia' nel dataset (copiate da monta_bracci.py dei bracci principali e dei bracci DefectFill):
lo script controlla che ci siano tutte, con la loro etichetta, e si ferma se ne manca una.
Uso: python3 monta_sf.py --dati /scratch.hpc/$USER/tf/work/det_tf"""
import argparse, json
from pathlib import Path

ap = argparse.ArgumentParser(); ap.add_argument("--dati", required=True); a = ap.parse_args()
D = Path(a.dati).resolve(); d = D / "folds" / "test_fisso"; Q = Path(__file__).resolve().parent
base = [l for l in (d / "train.txt").read_text().split() if l.strip()]
assert len(base) == 103, len(base)
extra = json.loads((Q / "bracci_main.json").read_text())["R+FLUX+CLASSICO"] + json.loads((Q / "bracci_df.json").read_text())["R+DF"]
assert len(extra) == 284, len(extra)
mancano = [e for e in extra if not (D / "images" / f"{e}.jpg").exists() or not (D / "labels" / f"{e}.txt").exists()]
if mancano:
    raise SystemExit(f"mancano {len(mancano)} immagini o etichette nel dataset, per esempio {mancano[:3]}: "
                     "rilanciare prima monta_bracci.py dei bracci principali e dei bracci DefectFill")
righe = base + [str(D / "images" / f"{e}.jpg") for e in extra]
lista = d / "train_R_FLUX_CLASSICO_DF.txt"; lista.write_text("\n".join(righe) + "\n")
print(f"R+FLUX+CLASSICO+DF {len(righe)} immagini -> {lista}")
