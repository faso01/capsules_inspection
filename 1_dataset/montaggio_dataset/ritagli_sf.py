# -*- coding: utf-8 -*-
"""Seconda fase (modifica 12): ritagli delle capsule delle immagini sintetiche, con le STESSE funzioni del 5/11.
Per ogni immagine sintetica e ogni riquadro della sua etichetta (classe 0 buona, 1 rotta, 2 vuota):
  - C-LR:   crop_square 128 px (margine 10%) + 110 feature con lo sfondo Lab stimato sull'immagine (image_bg_lab)
  - C-CNN0: lo stesso ritaglio 128 px + colore di sfondo det_cnn.estimate_bg sull'immagine ridotta a CLS_BG_SIZE
  - C-CNNp: ritaglio quadrato 224 px con lato 1,2 x il lato maggiore del riquadro, bordo riflesso (come pezzi_tf ritagli224)
Scrive:  <out>/sint.npz (ids, immagine, X, crops, bgs, y)  e  <out>/pool224/<stato>/<id>.jpg  e  <out>/dataset.json
dataset.json = per ognuno dei 5 dataset la lista delle immagini sintetiche (dai bracci.json registrati).
Uso: python ritagli_sf.py --bracci-main <bracci_principali/bracci> --bracci-df <bracci_df> --out <cartella>"""
import argparse, json, sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image, ImageOps

ap = argparse.ArgumentParser()
ap.add_argument("--bracci-main", required=True); ap.add_argument("--bracci-df", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--pezzi", required=True, help="cartella pezzi_test_fisso (common.py, features.py, det_cnn.py)")
a = ap.parse_args()
sys.path.insert(0, a.pezzi)
import det_cnn
from features import crop_features
from common import crop_square, image_bg_lab, CLS_BG_SIZE

STATI = ["buona", "rotta_tagliata", "vuota"]
BM, BD, OUT = Path(a.bracci_main), Path(a.bracci_df), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
jm = json.loads((BM / "bracci.json").read_text()); jd = json.loads((BD / "bracci.json").read_text())
DS = {"R+FLUX": jm["R+FLUX"], "R+CLASSICO": jm["R+CLASSICO"], "R+DF": jd["R+DF"], "R+FLUX+CLASSICO": jm["R+FLUX+CLASSICO"],
      "R+FLUX+CLASSICO+DF": jm["R+FLUX+CLASSICO"] + jd["R+DF"]}
assert [len(v) for v in DS.values()] == [210, 210, 74, 210, 284], [len(v) for v in DS.values()]
dove = {}
for B in (BM, BD):
    for p in (B / "immagini").glob("*.jpg"):
        dove[p.stem] = (p, B / "etichette" / f"{p.stem}.txt")
tutte = sorted({n for v in DS.values() for n in v})
mancano = [n for n in tutte if n not in dove]; assert not mancano, mancano[:5]
(OUT / "dataset.json").write_text(json.dumps(DS, indent=1))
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
        s = max(w * W, h * H) * 1.2                                   # ritagli224, identico a pezzi_tf.py
        x0, y0 = int(cx * W - s / 2), int(cy * H - s / 2); x1, y1 = x0 + int(s), y0 + int(s)
        pad = cv2.copyMakeBorder(im, max(0, -y0), max(0, y1 - H), max(0, -x0), max(0, x1 - W), cv2.BORDER_REFLECT)
        cc = pad[y0 + max(0, -y0):y1 + max(0, -y0), x0 + max(0, -x0):x1 + max(0, -x0)]
        cv2.imwrite(str(OUT / "pool224" / STATI[c] / f"{cid}.jpg"), cv2.resize(cc, (224, 224), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
    if (k + 1) % 50 == 0:
        print(f"{k + 1}/{len(tutte)} immagini, {len(ids)} capsule", flush=True)
np.savez_compressed(OUT / "sint.npz", ids=np.array(ids), immagine=np.array(imm), X=np.stack(X), crops=np.stack(crops), bgs=np.stack(bgs), y=np.array(y))
yy = np.array(y); im_arr = np.array(imm)
for d, lst in DS.items():
    m = np.isin(im_arr, lst); print(f"{d:20s} {len(lst)} immagini, {m.sum()} capsule sintetiche (buone, rotte, vuote) = {np.bincount(yy[m], minlength=3).tolist()}")
print("fatto:", len(tutte), "immagini,", len(ids), "capsule")
