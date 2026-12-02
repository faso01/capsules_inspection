# -*- coding: utf-8 -*-
"""Filtro delle immagini FLUX intere (protocollo, modifica 1): regola del 28/10 con il modello R seed 0 (addestrato sulle
sole sessioni di addestramento del test fisso). Un'immagine si tiene se il modello vi ritrova ogni capsula vera con
IoU >= 0,5 e nessun riquadro in piu' (post-elaborazione v3 del programma). Vale per G1, G2a, G2b, G3 (addestramento) e
R1, R3 (robustezza). Le modifiche locali (G4, R2) non passano dal filtro: le posizioni non cambiano per costruzione.
Scrive filtro_tf.csv: immagine, gruppo, foto, capsule_vere, riquadri, abbinate, accettata.
Uso: python filtra_tf.py --flux <uscite FLUX> --g2a <diffusione/foto_flux> --pesi R__s0/weights/last.pt --out filtro_tf.csv"""
import argparse, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image
from scipy.optimize import linear_sum_assignment

Q = Path(__file__).resolve().parent; sys.path.insert(0, str(Q))
import solo_yolo_copia as S

ap = argparse.ArgumentParser()
ap.add_argument("--flux", required=True); ap.add_argument("--g2a", default=""); ap.add_argument("--pesi", required=True)
ap.add_argument("--out", required=True)
a = ap.parse_args()
m = pd.read_csv(Q / "capsule_master.csv")
g2a = set(open(Q / "g2a_foto.txt").read().split())
R = S.Rilevatore([a.pesi])
voci = []
for uso, gruppi in (("addestramento", ("G1", "G2b", "G3")), ("robustezza", ("R1", "R3"))):
    for g in gruppi:
        for p in sorted((Path(a.flux) / uso / g / "intere").glob("*.jpg")):
            voci.append((g, p, p.stem.split("__")[0]))
if a.g2a:
    for f in sorted(g2a):
        p = Path(a.g2a) / f"{f}_fluxbianco.jpg"
        if p.exists():
            voci.append(("G2a", p, f))
righe = []
for g, p, foto in voci:
    img = cv2.cvtColor(np.asarray(Image.open(p).convert("RGB")), cv2.COLOR_RGB2BGR)
    pred = R.predici(img)
    veri = [(r.bbox_x - r.bbox_w / 2, r.bbox_y - r.bbox_h / 2, r.bbox_x + r.bbox_w / 2, r.bbox_y + r.bbox_h / 2) for r in m[m["image_id"] == foto].itertuples()]
    coppie = 0
    if veri and pred:
        I = np.array([[S.iou(v, b[2]) for b in pred] for v in veri]); ri, ci = linear_sum_assignment(-I)
        coppie = int(sum(I[i, j] >= 0.5 for i, j in zip(ri, ci)))
    ok = coppie == len(veri) == len(pred)
    righe.append(dict(immagine=p.stem, gruppo=g, foto=foto, capsule_vere=len(veri), riquadri=len(pred), abbinate=coppie, accettata=ok))
T = pd.DataFrame(righe); T.to_csv(a.out, index=False)
print(T.groupby("gruppo")["accettata"].agg(["size", "sum"]).rename(columns={"size": "immagini", "sum": "accettate"}).to_string())
