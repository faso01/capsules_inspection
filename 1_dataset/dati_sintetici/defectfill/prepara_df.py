# -*- coding: utf-8 -*-
"""Prova esplorativa DefectFill (modifica 9). Prepara i dati, sul PC o nell'ambiente di Claude (non serve la GPU):
  riferimenti/<tipo>/   ritagli 512x512 di capsule difettose VERE delle sessioni di addestramento, con la maschera
  bersagli/             ritagli 512x512 delle 258 capsule buone di G4, con la maschera della zona da ridisegnare
Ritaglio identico a quello di FLUX per G4 (genera.py): quadrato di lato 2,2 x il lato maggiore del riquadro, centrato
sulla capsula, la parte fuori foto riempita con il colore mediano. Cosi' componi.py (gia' usato per G4) rimette i
ritagli generati nella foto con la stessa geometria.
Maschera = unione di (a) l'ellisse del riquadro allargata di k (rotta 1,35, vuota 1,15: come MASCHERA di FLUX) e (b) la
maschera SAM 2 della capsula dilatata del 2% del lato; tolte le maschere SAM delle ALTRE capsule.
Tipi (riferimenti) e a quali bersagli servono:
  blu_rotta    <- blu rotte vere          -> blu rotte
  verde_rotta  <- verdi rotte vere        -> verdi rotte
  verde_vuota  <- verdi vuote vere        -> verdi vuote E gialle vuote (nessuna gialla vuota vera in addestramento)
  gialla_rotta <- gialle rotte vere (31/8 sul verde e 14/10 sul bianco) -> gialle rotte
Uso: python prepara_df.py --foto-dir <foto> --maschere <maschere SAM 2> --master capsule_master.csv --split split.csv
     --piano piano.csv --out dati_df"""
import argparse, json
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ap = argparse.ArgumentParser()
for k in ("--foto-dir", "--maschere", "--master", "--split", "--piano", "--out"):
    ap.add_argument(k, required=True)
a = ap.parse_args()
R = 512
LATO = 2.2
K = {"rotta": 1.35, "vuota": 1.15}
OUT = Path(a.out)
foto_path = {p.stem: p for p in Path(a.foto_dir).rglob("*.jpg")}
m = pd.read_csv(a.master); m["stato"] = m["defect_type"].fillna("buona")
tr = set(pd.read_csv(a.split).query("insieme == 'addestramento'")["foto"])
_cache = {}


def foto(f):
    if f not in _cache:
        _cache.clear()
        A = np.asarray(ImageOps.exif_transpose(Image.open(foto_path[f])).convert("RGB"))
        mk = {}
        pj, pz = Path(a.maschere) / f"{f}.json", Path(a.maschere) / f"{f}.npz"
        if pj.exists():
            info = json.loads(pj.read_text()); z = np.load(pz)
            for cid, v in info["capsule"].items():
                h, w = v["forma"]
                mk[cid] = (v["finestra"], np.unpackbits(z[cid])[: h * w].reshape(h, w).astype(bool))
        _cache[f] = (A, mk)
    return _cache[f]


def ritaglio(f, cid, tipo_maschera):
    A, mk = foto(f); H, W = A.shape[:2]
    b = m.set_index("capsule_id").loc[cid]
    cx, cy, bw, bh = b.bbox_x * W, b.bbox_y * H, b.bbox_w * W, b.bbox_h * H
    lato = int(round(LATO * max(bw, bh))); x0 = int(round(cx - lato / 2)); y0 = int(round(cy - lato / 2))
    ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + lato), min(H, y0 + lato)
    dentro = A[ay0:ay1, ax0:ax1]
    tela = np.empty((lato, lato, 3), np.uint8); tela[:] = np.median(dentro.reshape(-1, 3), axis=0).astype(np.uint8)
    tela[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = dentro

    def in_ritaglio(c):
        (X0, Y0, X1, Y1), s = mk[c]
        out = np.zeros((lato, lato), np.uint8)
        sx0, sy0, sx1, sy1 = max(X0, x0), max(Y0, y0), min(X1, x0 + lato), min(Y1, y0 + lato)
        if sx1 > sx0 and sy1 > sy0:
            out[sy0 - y0:sy1 - y0, sx0 - x0:sx1 - x0] = s[sy0 - Y0:sy1 - Y0, sx0 - X0:sx1 - X0]
        return out

    M = np.zeros((lato, lato), np.uint8)
    k = K[tipo_maschera]
    cv2.ellipse(M, (int(round(cx - x0)), int(round(cy - y0))), (int(round(bw / 2 * k)), int(round(bh / 2 * k))), 0, 0, 360, 1, -1)
    sam = cid in mk
    if sam:
        d = max(1, int(0.02 * lato))
        M |= cv2.dilate(in_ritaglio(cid), np.ones((2 * d + 1, 2 * d + 1), np.uint8))
    for c in mk:
        if c != cid:
            M[in_ritaglio(c) > 0] = 0
    img = Image.fromarray(tela).resize((R, R), Image.LANCZOS)
    msk = Image.fromarray(M * 255).resize((R, R), Image.NEAREST)
    return img, msk, dict(x0=x0, y0=y0, lato=lato, sam=sam, quota_maschera=round(float(M.mean()), 3))


TIPI = {"blu_rotta": ("blu", "rotta_tagliata", "rotta"), "verde_rotta": ("verde", "rotta_tagliata", "rotta"),
        "verde_vuota": ("verde", "vuota", "vuota"), "gialla_rotta": ("giallo", "rotta_tagliata", "rotta")}
righe = []
for tipo, (col, st, tm) in TIPI.items():
    sel = m[m["image_id"].isin(tr) & (m["color"] == col) & (m["stato"] == st)].sort_values(["image_id", "capsule_id"])
    (OUT / "riferimenti" / tipo).mkdir(parents=True, exist_ok=True)
    for r in sel.itertuples():
        img, msk, info = ritaglio(r.image_id, r.capsule_id, tm)
        img.save(OUT / "riferimenti" / tipo / f"{r.capsule_id}.jpg", quality=95); msk.save(OUT / "riferimenti" / tipo / f"{r.capsule_id}_mask.png")
        righe.append(dict(tipo=tipo, foto=r.image_id, sessione=r.batch, capsule_id=r.capsule_id, **info))
pd.DataFrame(righe).to_csv(OUT / "riferimenti.csv", index=False)
print(pd.DataFrame(righe).groupby(["tipo", "sessione"]).size().to_string())

DESTINO = {("blu", "rotta"): "blu_rotta", ("verde", "rotta"): "verde_rotta", ("verde", "vuota"): "verde_vuota",
           ("giallo", "vuota"): "verde_vuota", ("giallo", "rotta"): "gialla_rotta"}
p = pd.read_csv(a.piano, dtype=str).fillna(""); p = p[p["gruppo"] == "G4"]
col = m.set_index("capsule_id")["color"]
(OUT / "bersagli").mkdir(parents=True, exist_ok=True); righe = []
for r in p.itertuples():
    img, msk, info = ritaglio(r.foto, r.capsule_id, r.richiesta)
    img.save(OUT / "bersagli" / f"{r.lavoro}.jpg", quality=95); msk.save(OUT / "bersagli" / f"{r.lavoro}_mask.png")
    righe.append(dict(lavoro=r.lavoro, foto=r.foto, capsule_id=r.capsule_id, colore=col[r.capsule_id], richiesta=r.richiesta,
                      tipo=DESTINO[(col[r.capsule_id], r.richiesta)], **info))
B = pd.DataFrame(righe); B.to_csv(OUT / "bersagli.csv", index=False)
print(B.groupby(["tipo", "colore", "richiesta"]).size().to_string())
print("senza maschera SAM:", int((~B.sam).sum()), "bersagli;", "quota maschera mediana", B.quota_maschera.median())
