# -*- coding: utf-8 -*-
"""Prova esplorativa DefectFill (modifica 9): monta i bracci R+DF e, se servono, R+G4CLK.
  R+DF    le 103 foto reali + le 74 foto di G4 composte con le sole modifiche DefectFill tenute dal controllo alla cieca
          (le capsule scartate restano buone, come in origine)
  R+G4CLK le 103 foto reali + le stesse 74 foto con il metodo classico (difetti veri incollati) sulle STESSE capsule
          tenute; solo se le modifiche tenute sono meno di 200 (regola della modifica 9)
Le composizioni si fanno prima con lo stesso elenco di esclusioni: componi.py --gruppo G4 --escludi (DefectFill) e
classico.py --gruppo G4 --escludi (classico). Immagini ridotte a meta' come negli altri bracci.
Scrive in <out>: immagini/, etichette/, bracci.json, per monta_bracci.py.
Uso: python prepara_bracci_df.py --df <uscite DF> --classico <uscite classiche con le stesse esclusioni> --out bracci_df"""
import argparse, json
from pathlib import Path
import pandas as pd
from PIL import Image

ap = argparse.ArgumentParser(); ap.add_argument("--df", required=True); ap.add_argument("--classico", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
OUT = Path(a.out); (OUT / "immagini").mkdir(parents=True, exist_ok=True); (OUT / "etichette").mkdir(exist_ok=True)
CL = {"buona": 0, "rotta_tagliata": 1, "vuota": 2}
F, C = Path(a.df) / "addestramento" / "G4", Path(a.classico) / "addestramento" / "G4"
sf = pd.read_csv(F / "G4_stati.csv")
tenute = int(sf["modificata"].sum())
bracci = {"R+DF": []}
if tenute < 200:
    sc = pd.read_csv(C / "G4_stati.csv")
    if not sf.set_index("capsule_id")["stato"].equals(sc.set_index("capsule_id")["stato"].reindex(sf["capsule_id"])):
        raise SystemExit("stati diversi tra DefectFill e classico: --escludi non applicato allo stesso modo")
    bracci["R+G4CLK"] = []


def metti(src, nome, g):
    im = Image.open(src); im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(OUT / "immagini" / f"{nome}.jpg", quality=95)
    (OUT / "etichette" / f"{nome}.txt").write_text("".join(f"{CL[r.stato]} {r.bbox_x:.6f} {r.bbox_y:.6f} {r.bbox_w:.6f} {r.bbox_h:.6f}\n" for r in g.itertuples()))


for f, g in sf.groupby("foto_originale"):
    n = f"{f}__G4df__defectfill"; metti(F / "composte" / f"{f}__G4.jpg", n, g); bracci["R+DF"].append(n)
    if "R+G4CLK" in bracci:
        n = f"{f}__G4k__classico"; metti(C / "composte" / f"{f}__G4.jpg", n, g); bracci["R+G4CLK"].append(n)
(OUT / "bracci.json").write_text(json.dumps(bracci, indent=1))
print(f"modifiche DefectFill tenute: {tenute} su 258 richieste; bracci: "
      + ", ".join(f"{k} ({len(v)} foto)" for k, v in bracci.items()))
