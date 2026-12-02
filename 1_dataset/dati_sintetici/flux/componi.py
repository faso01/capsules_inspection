# -*- coding: utf-8 -*-
"""[versione v2, modifica 4 del 7/11: opzione --accorda] Compone le modifiche locali (G4, R2) sulle foto intere, su CPU, dopo genera.py.
Per ogni foto: foto raddrizzata originale; ogni ritaglio modificato da FLUX entra solo dentro la sua maschera
(ellisse attorno alla capsula per G4; anello attorno alla capsula per R2, che lascia la capsula identica), sfumata,
e mai sulle altre capsule. Con --escludi si saltano i lavori scartati al controllo (la capsula resta com'era).
Scrive <out>/<uso>/<gruppo>/composte/<foto>__<gruppo>.jpg (piena risoluzione) e <gruppo>_stati.csv (stato di ogni
capsula nella foto composta: per G4 lo stato richiesto se il lavoro e' tenuto, altrimenti quello vero).
Uso: python componi.py --gruppo G4 --uscite <uscite> --foto-dir <foto> [--escludi scartati.csv] [--solo-foto N]"""
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFilter, ImageDraw
from prompts import MASCHERA, LATO_RITAGLIO, SFUMATURA

ap = argparse.ArgumentParser()
ap.add_argument("--gruppo", required=True); ap.add_argument("--uscite", required=True); ap.add_argument("--foto-dir", required=True)
ap.add_argument("--piano", default=str(Path(__file__).with_name("piano.csv")))
ap.add_argument("--capsule", default=str(Path(__file__).with_name("capsule_box.csv")))
ap.add_argument("--escludi", default=""); ap.add_argument("--solo-foto", type=int, default=0)
ap.add_argument("--accorda", action="store_true", help="modifica 4: accorda luminosita' e colore del ritaglio FLUX alla foto")
ap.add_argument("--controllo", action="store_true", help="salva anche prima/dopo di ogni capsula modificata")
a = ap.parse_args()

SOTTO = {"bianco_20261013": "bianco_20261013", "bianco_20261014": "bianco_20261014", "bianco_20261015": "bianco_20261015"}
piano = pd.read_csv(a.piano, dtype=str).fillna("")
piano = piano[(piano["gruppo"] == a.gruppo) & (piano["tipo"] == "locale")]
box = pd.read_csv(a.capsule)
esclusi = set(pd.read_csv(a.escludi)["lavoro"]) if a.escludi else set()
uso = piano["uso"].iloc[0]
base = Path(a.uscite) / uso / a.gruppo
(base / "composte").mkdir(parents=True, exist_ok=True)


def ellisse(n, cx, cy, ax, ay):
    yy, xx = np.mgrid[0:n, 0:n]
    return (((xx - cx) / ax) ** 2 + ((yy - cy) / ay) ** 2 <= 1).astype(np.float32)


def maschera(lato, x0, y0, b, W, H, richiesta, altre):
    cx, cy = b.bbox_x * W - x0, b.bbox_y * H - y0
    ax, ay = b.bbox_w * W / 2, b.bbox_h * H / 2
    p = MASCHERA[richiesta]
    if p["tipo"] == "capsula":
        m = ellisse(lato, cx, cy, ax * p["k"], ay * p["k"])
    else:
        m = ellisse(lato, cx, cy, ax * p["k_out"], ay * p["k_out"])
    sig = SFUMATURA * lato
    m = np.asarray(Image.fromarray((m * 255).astype(np.uint8)).filter(ImageFilter.GaussianBlur(sig)), dtype=np.float32) / 255
    if p["tipo"] == "anello":                      # la capsula stessa resta identica, bordo netto
        m[ellisse(lato, cx, cy, ax * p["k_in"], ay * p["k_in"]) > 0] = 0
    for o in altre.itertuples():                   # mai sulle altre capsule
        ox0, oy0 = int((o.bbox_x - o.bbox_w / 2) * W - x0), int((o.bbox_y - o.bbox_h / 2) * H - y0)
        ox1, oy1 = int((o.bbox_x + o.bbox_w / 2) * W - x0), int((o.bbox_y + o.bbox_h / 2) * H - y0)
        m[max(0, oy0):max(0, oy1), max(0, ox0):max(0, ox1)] = 0
    return m


righe_stati, n_foto, guadagni = [], 0, []
for foto, g in piano.groupby("foto"):
    if a.solo_foto and n_foto >= a.solo_foto:
        break
    sess = g["sessione"].iloc[0]
    img = ImageOps.exif_transpose(Image.open(Path(a.foto_dir) / SOTTO.get(sess, "verde") / f"{foto}.jpg")).convert("RGB")
    W, H = img.size
    arr = np.asarray(img, dtype=np.float32).copy()
    bf = box[box["foto"] == foto].set_index("capsule_id")
    nuovo_stato = {}
    for r in g.itertuples(index=False):
        rit = base / "ritagli" / f"{r.lavoro}.jpg"
        if r.lavoro in esclusi or not rit.exists():
            continue
        b = bf.loc[r.capsule_id]
        lato = int(round(LATO_RITAGLIO[r.richiesta] * max(b.bbox_w * W, b.bbox_h * H)))
        x0 = int(round(b.bbox_x * W - lato / 2)); y0 = int(round(b.bbox_y * H - lato / 2))   # come genera.py: capsula al centro
        mod = np.asarray(Image.open(rit).convert("RGB").resize((lato, lato)), dtype=np.float32)
        m = maschera(lato, x0, y0, b, W, H, r.richiesta, bf.drop(index=r.capsule_id))[..., None]
        # solo la parte del ritaglio che cade dentro la foto
        ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + lato), min(H, y0 + lato)
        sx0, sy0 = ax0 - x0, ay0 - y0; sx1, sy1 = sx0 + (ax1 - ax0), sy0 + (ay1 - ay0)
        prima = arr[ay0:ay1, ax0:ax1].copy()
        mm = m[sy0:sy1, sx0:sx1]
        if a.accorda:   # modifica 4: FLUX schiarisce il ritaglio; guadagno per canale stimato fuori dalla maschera
            p = MASCHERA[r.richiesta]; kk = p.get("k_out", p.get("k"))
            fuori = ellisse(lato, b.bbox_x * W - x0, b.bbox_y * H - y0, b.bbox_w * W / 2 * kk, b.bbox_h * H / 2 * kk)[sy0:sy1, sx0:sx1] == 0
            for o in bf.itertuples():   # niente capsule nella stima
                ox0, oy0 = int((o.bbox_x - o.bbox_w / 2) * W - ax0), int((o.bbox_y - o.bbox_h / 2) * H - ay0)
                ox1, oy1 = int((o.bbox_x + o.bbox_w / 2) * W - ax0), int((o.bbox_y + o.bbox_h / 2) * H - ay0)
                fuori[max(0, oy0):max(0, oy1), max(0, ox0):max(0, ox1)] = False
            if fuori.sum() > 1000:
                g = np.median(prima[fuori], axis=0) / np.maximum(np.median(mod[sy0:sy1, sx0:sx1][fuori], axis=0), 1)
                mod = mod * g
                guadagni.append(dict(lavoro=r.lavoro, gR=g[0], gG=g[1], gB=g[2], pixel=int(fuori.sum())))
        arr[ay0:ay1, ax0:ax1] = prima * (1 - mm) + mod[sy0:sy1, sx0:sx1] * mm
        if r.richiesta in ("rotta", "vuota"):
            nuovo_stato[r.capsule_id] = "rotta_tagliata" if r.richiesta == "rotta" else "vuota"
        if a.controllo:
            c = base / "controllo"; c.mkdir(exist_ok=True)
            pp = Image.fromarray(prima.astype(np.uint8)).resize((400, 400)); dd = Image.fromarray(arr[ay0:ay1, ax0:ax1].astype(np.uint8)).resize((400, 400))
            aff = Image.new("RGB", (810, 400), (255, 255, 255)); aff.paste(pp, (0, 0)); aff.paste(dd, (410, 0))
            aff.save(c / f"{r.lavoro}.jpg", quality=88)
    out = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    out.save(base / "composte" / f"{foto}__{a.gruppo}.jpg", quality=95)
    for cid, b in bf.iterrows():
        righe_stati.append(dict(foto=f"{foto}__{a.gruppo}", foto_originale=foto, capsule_id=cid,
                                stato=nuovo_stato.get(cid, b["stato"]), modificata=cid in nuovo_stato,
                                bbox_x=b.bbox_x, bbox_y=b.bbox_y, bbox_w=b.bbox_w, bbox_h=b.bbox_h))
    n_foto += 1
    print(f"{foto}: {len(nuovo_stato)} capsule cambiate", flush=True)
pd.DataFrame(righe_stati).to_csv(base / f"{a.gruppo}_stati.csv", index=False)
if guadagni:
    pd.DataFrame(guadagni).to_csv(base / f"{a.gruppo}_guadagni.csv", index=False)
print(f"{n_foto} foto composte in {base / 'composte'}")
