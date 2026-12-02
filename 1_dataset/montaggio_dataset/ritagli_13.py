# -*- coding: utf-8 -*-
"""Modifica 13: ritagli delle capsule di R+G4CL e R+G4CLK con le STESSE operazioni di ritagli_sf.py (modifica 12):
C-LR crop_square 128 px + 110 feature con sfondo Lab dell'immagine; C-CNN0 stesso ritaglio + sfondo det_cnn.estimate_bg;
C-CNNp ritaglio 224 px, lato 1,2 x il lato maggiore del riquadro, bordo riflesso.
R+COPIE non ha ritagli nuovi: dataset_13.json elenca, per ogni copia, i capsule_id veri della foto (capsule_master.csv),
ripetuti quante volte la foto compare nella lista registrata.
Uso: python ritagli_13.py --esplorativo <bracci_esplorativo> --df <bracci_df> --main <bracci_principali/bracci>
                          --master capsule_master.csv --reali train.npz --pezzi <pezzi_test_fisso> --out <cartella>"""
import argparse, json, sys
from collections import Counter
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ap = argparse.ArgumentParser()
for k in ("esplorativo", "df", "main", "master", "reali", "pezzi", "out"):
    ap.add_argument("--" + k, required=True)
a = ap.parse_args()
sys.path.insert(0, a.pezzi)
import det_cnn
from features import crop_features
from common import crop_square, image_bg_lab, CLS_BG_SIZE

STATI = ["buona", "rotta_tagliata", "vuota"]
BE, BD, BM, OUT = Path(a.esplorativo), Path(a.df), Path(a.main), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
DS = {"R+G4CL": json.loads((BE / "bracci.json").read_text())["R+G4CL"], "R+G4CLK": json.loads((BD / "bracci.json").read_text())["R+G4CLK"]}
copie = json.loads((BM / "bracci.json").read_text())["R+COPIE"]
assert [len(v) for v in DS.values()] == [74, 74] and len(copie) == 210
# R+COPIE: capsule vere ripetute
M = pd.read_csv(a.master); ids_reali = set(np.load(a.reali)["ids"].tolist())
quante = Counter(e.split(":", 1)[1] for e in copie); lista = []
for foto, k in sorted(quante.items()):
    c = sorted(set(M.loc[M.image_id == foto, "capsule_id"]) & ids_reali); assert c, foto
    lista += c * k
DS_OUT = dict(DS); DS_OUT["R+COPIE"] = {"copie_capsule_id": lista}
(OUT / "dataset_13.json").write_text(json.dumps(DS_OUT, indent=1))
print(f"R+COPIE: {len(copie)} copie di {len(quante)} foto -> {len(lista)} capsule ripetute")
dove = {p.stem: (p, B / "etichette" / f"{p.stem}.txt") for B in (BE, BD) for p in (B / "immagini").glob("*.jpg")}
tutte = sorted({n for v in DS.values() for n in v}); assert all(n in dove for n in tutte)
for s in STATI:
    (OUT / "pool224" / s).mkdir(parents=True, exist_ok=True)
ids, imm, X, crops, bgs, y = [], [], [], [], [], []
for k, n in enumerate(tutte):
    p, lab = dove[n]
    im = cv2.cvtColor(np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB")), cv2.COLOR_RGB2BGR); H, W = im.shape[:2]
    righe = [list(map(float, l.split())) for l in lab.read_text().split("\n") if l.strip()]
    boxes = np.array([r[1:5] for r in righe], np.float32)
    lab_bg = image_bg_lab(im, boxes)
    bgr_bg = det_cnn.estimate_bg(cv2.resize(im, CLS_BG_SIZE, interpolation=cv2.INTER_AREA))
    for j, r in enumerate(righe):
        c, (cx, cy, w, h) = int(r[0]), r[1:5]
        cid = f"{n}__c{j:02d}"
        cr = crop_square(im, cx, cy, w, h)
        ids.append(cid); imm.append(n); X.append(crop_features(cr, lab_bg)); crops.append(cr); bgs.append(bgr_bg); y.append(c)
        s = max(w * W, h * H) * 1.2
        x0, y0 = int(cx * W - s / 2), int(cy * H - s / 2); x1, y1 = x0 + int(s), y0 + int(s)
        pad = cv2.copyMakeBorder(im, max(0, -y0), max(0, y1 - H), max(0, -x0), max(0, x1 - W), cv2.BORDER_REFLECT)
        cc = pad[y0 + max(0, -y0):y1 + max(0, -y0), x0 + max(0, -x0):x1 + max(0, -x0)]
        cv2.imwrite(str(OUT / "pool224" / STATI[c] / f"{cid}.jpg"), cv2.resize(cc, (224, 224), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if (k + 1) % 20 == 0:
        print(f"{k + 1}/{len(tutte)} immagini, {len(ids)} capsule", flush=True)
np.savez_compressed(OUT / "sint13.npz", ids=np.array(ids), immagine=np.array(imm), X=np.stack(X), crops=np.stack(crops), bgs=np.stack(bgs), y=np.array(y))
yy = np.array(y); im_arr = np.array(imm)
for d, lst in DS.items():
    m = np.isin(im_arr, lst); print(f"{d:10s} {len(lst)} immagini, {m.sum()} capsule (buone, rotte, vuote) = {np.bincount(yy[m], minlength=3).tolist()}")
