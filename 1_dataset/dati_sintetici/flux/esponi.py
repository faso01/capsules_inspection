# -*- coding: utf-8 -*-
"""Modifica 6 (9/11/2026): riporta l'esposizione delle immagini FLUX sul bianco a quella delle foto vere sul bianco di
ADDESTRAMENTO (14/10). FLUX le rende sovraesposte (sfondo L* 93-100 contro circa 76 delle foto vere), mentre il
contrasto capsula-sfondo e' gia' piu' alto del vero: non si aumenta il contrasto, si abbassa l'esposizione.
Per ogni immagine: un solo guadagno g in luce lineare (come una esposizione piu' corta), uguale per i tre canali, scelto
per bisezione in modo che la mediana di L* dello sfondo (fuori dai riquadri delle capsule allargati di 10 px) sia uguale
al riferimento. Riferimento = mediana, sulle foto del 14/10 di addestramento, della mediana di L* dello sfondo.
Le sessioni bianche di test (13/10, 15/10) non si usano.
Uso: python esponi.py riferimento --foto-dir <foto 14/10> --master capsule_master.csv --split split.csv
     python esponi.py applica --entrata <cartella> --uscita <cartella> --master capsule_master.csv --rif <valore> [--suffisso-g2a]"""
import argparse, glob, os
import numpy as np, pandas as pd, cv2
from PIL import Image, ImageOps

ap = argparse.ArgumentParser(); ap.add_argument("azione", choices=["riferimento", "applica"])
ap.add_argument("--foto-dir"); ap.add_argument("--master", required=True); ap.add_argument("--split")
ap.add_argument("--entrata"); ap.add_argument("--uscita"); ap.add_argument("--rif", type=float)
a = ap.parse_args()
m = pd.read_csv(a.master)


def sfondo(H, W, foto):
    d = np.ones((H, W), bool)
    for b in m[m["image_id"] == foto].itertuples():
        x0, x1 = int((b.bbox_x - b.bbox_w / 2) * W) - 10, int((b.bbox_x + b.bbox_w / 2) * W) + 10
        y0, y1 = int((b.bbox_y - b.bbox_h / 2) * H) - 10, int((b.bbox_y + b.bbox_h / 2) * H) + 10
        d[max(0, y0):max(0, y1), max(0, x0):max(0, x1)] = False
    return d


def L_sfondo(rgb, sf):
    return float(np.median(cv2.cvtColor(rgb, cv2.COLOR_RGB2LAB)[..., 0][sf].astype(float)) * 100 / 255)


lin = lambda x: np.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)
srgb = lambda y: np.clip(np.where(y <= 0.0031308, 12.92 * y, 1.055 * np.power(np.clip(y, 0, None), 1 / 2.4) - 0.055), 0, 1)


def foto_di(nome):
    return nome.split("__")[0].replace("_fluxbianco", "")


if a.azione == "riferimento":
    s = pd.read_csv(a.split); tr = set(s.loc[s["insieme"] == "addestramento", "foto"].astype(str))
    v = []
    for p in sorted(glob.glob(os.path.join(a.foto_dir, "*.jpg"))):
        f = os.path.basename(p)[:-4]
        if f in tr and (m["image_id"] == f).any():
            im = np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB")); v.append(L_sfondo(im, sfondo(*im.shape[:2], f)))
    print(f"foto 14/10 di addestramento: {len(v)}; L* sfondo mediana {np.median(v):.2f} (min {min(v):.1f}, max {max(v):.1f})")
else:
    os.makedirs(a.uscita, exist_ok=True); righe = []
    for p in sorted(glob.glob(os.path.join(a.entrata, "*.jpg"))):
        nome = os.path.basename(p)[:-4]; f = foto_di(nome)
        im = np.asarray(Image.open(p).convert("RGB")); sf = sfondo(*im.shape[:2], f); prima = L_sfondo(im, sf)
        y = lin(im.astype(np.float64) / 255); lo, hi = 0.05, 1.0
        for _ in range(30):
            g = (lo + hi) / 2; out = (srgb(y * g) * 255 + 0.5).astype(np.uint8)
            lo, hi = (lo, g) if L_sfondo(out, sf) > a.rif else (g, hi)
        Image.fromarray(out).save(os.path.join(a.uscita, nome + ".jpg"), quality=95)
        righe.append(dict(immagine=nome, foto=f, L_sfondo_prima=round(prima, 2), L_sfondo_dopo=round(L_sfondo(out, sf), 2), guadagno=round(g, 4)))
    T = pd.DataFrame(righe); T.to_csv(os.path.join(a.uscita, "esposizione.csv"), index=False)
    print(f"{len(T)} immagini; guadagno mediano {T.guadagno.median():.3f} (min {T.guadagno.min():.3f}, max {T.guadagno.max():.3f})")
