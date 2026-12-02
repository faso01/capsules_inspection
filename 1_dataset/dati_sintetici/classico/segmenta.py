# -*- coding: utf-8 -*-
"""Segmenta ogni capsula delle foto di partenza con SAM 2 (Ultralytics, sam2.1_b.pt), guidato dal riquadro vero.
Per ogni foto scrive <out>/<foto>.npz: per ogni capsula la maschera dentro il riquadro allargato dell'8%.
Una maschera che copre meno del 30% o piu' del 95% del riquadro si segna "dubbia" (si usa l'ellisse del riquadro).
Uso: python segmenta.py --foto-dir <cartella con le foto, anche in sottocartelle> --capsule capsule_master.csv --out maschere"""
import argparse, json, time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ap = argparse.ArgumentParser()
ap.add_argument("--foto-dir", required=True); ap.add_argument("--capsule", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--modello", default="sam2.1_b.pt")
a = ap.parse_args()
from ultralytics import SAM
sam = SAM(a.modello)
m = pd.read_csv(a.capsule)
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
foto = {p.stem: p for p in Path(a.foto_dir).rglob("*.jpg")}
lista = sorted(set(m["image_id"]) & set(foto))
log = {}
for k, f in enumerate(lista, 1):
    dst = out / f"{f}.npz"
    if dst.exists():
        continue
    t0 = time.time()
    img = np.asarray(ImageOps.exif_transpose(Image.open(foto[f])).convert("RGB"))
    H, W = img.shape[:2]
    g = m[m["image_id"] == f].sort_values("capsule_id")
    boxes, finestre = [], []
    for r in g.itertuples():
        x0, y0, x1, y1 = (r.bbox_x - r.bbox_w / 2) * W, (r.bbox_y - r.bbox_h / 2) * H, (r.bbox_x + r.bbox_w / 2) * W, (r.bbox_y + r.bbox_h / 2) * H
        boxes.append([x0, y0, x1, y1])
        dx, dy = 0.08 * (x1 - x0), 0.08 * (y1 - y0)
        finestre.append([max(0, int(x0 - dx)), max(0, int(y0 - dy)), min(W, int(x1 + dx) + 1), min(H, int(y1 + dy) + 1)])
    res = sam(img[:, :, ::-1], bboxes=boxes, verbose=False)[0]
    mk = res.masks.data.cpu().numpy() > 0.5
    salva, info = {}, {}
    for i, r in enumerate(g.itertuples()):
        X0, Y0, X1, Y1 = finestre[i]
        sub = mk[i][Y0:Y1, X0:X1]
        bx = boxes[i]; area_box = (bx[2] - bx[0]) * (bx[3] - bx[1])
        quota = float(sub.sum() / area_box)
        dubbia = quota < 0.30 or quota > 0.95
        if dubbia:   # ellisse inscritta nel riquadro
            yy, xx = np.mgrid[Y0:Y1, X0:X1]
            cx, cy, ax_, ay_ = (bx[0] + bx[2]) / 2, (bx[1] + bx[3]) / 2, (bx[2] - bx[0]) / 2, (bx[3] - bx[1]) / 2
            sub = ((xx - cx) / ax_) ** 2 + ((yy - cy) / ay_) ** 2 <= 1
        salva[r.capsule_id] = np.packbits(sub)
        info[r.capsule_id] = dict(finestra=[X0, Y0, X1, Y1], forma=list(sub.shape), quota=round(quota, 3), dubbia=bool(dubbia))
    np.savez_compressed(dst, **salva)
    (out / f"{f}.json").write_text(json.dumps(dict(misura=[W, H], capsule=info)))
    nd = sum(v["dubbia"] for v in info.values())
    print(f"{k}/{len(lista)} {f}: {len(info)} capsule, {nd} dubbie, {time.time() - t0:.0f} s", flush=True)
print("segmentazione finita")
