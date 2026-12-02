# -*- coding: utf-8 -*-
"""Bolla e peso sul test fisso (protocollo, sezioni 5.3-5.4 e 6), livello 1 (riquadri veri). Scritto il 5/11/2026.
Taratura sul 28/7 (305 gialle buone pesate, bolle a mano: 299), test sulle 84 gialle buone pesate del 3/8 con le bolle
disegnate a mano da Andrea. Con --solo-taratura gira solo sul 28/7 (collaudo: il 28/7 e' addestramento).
Misure della bolla (stessa scala per tutte: raggio equivalente in px della foto / scala della foto, come il programma):
  B-MANO    ellissi di CVAT (aree sommate se piu' bolle)
  B-SEG     YOLO26n-seg finale_174 (e tutte_349 a parte), ritaglio 320 px e media su 4 orientamenti (solo_yolo.Bolla)
  B-UNET    U-Net del 14/10, ritaglio 160 px, come valuta_catena.py del 27/10
  B-HOUGH   cerchio di Hough con CLAHE (bolla2.py del 13/10, parametri invariati) sul ritaglio 320 px
Accordo con la mano: correlazione del raggio, IoU con l'ellisse principale disegnata (sul ritaglio 320 px).
Peso, per ogni misura (retta ricalcolata sul 28/7 con la stessa misura):
  P-RETTA   peso = a + b x bolla;  P-AREA  a + b x bolla^2;  P-ESP  a + b x bolla^k (k stimato sul 28/7)
  P-ARIA    classi di aria sui terzili del lotto (e soglie fisse dai terzili del 28/7)
  P-RIT3    P-RETTA con l'intercetta ritarata da 3 capsule pesate del 3/8 (2000 estrazioni; errore sulle altre 81)
Termini di confronto: peso medio del 28/7; per P-RIT3 la media delle stesse 3 pesate.
Uso: python valuta_peso.py --foto-dir <foto> --bolle-28 export_20260728_bubble.zip [--bolle-38 export_3-8.zip]
     --pesi-seg finale_174.pt --pesi-seg2 tutte_349.pt --unet bolla_unet.pt --out risultati_peso [--solo-taratura]"""
import argparse, math, sys
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

Q = Path(__file__).resolve().parent
sys.path.insert(0, str(Q))
import solo_yolo_copia as S
import build_master as BM

ap = argparse.ArgumentParser()
ap.add_argument("--foto-dir", required=True); ap.add_argument("--bolle-28", required=True); ap.add_argument("--bolle-38", default="")
ap.add_argument("--pesi-seg", required=True); ap.add_argument("--pesi-seg2", default=""); ap.add_argument("--unet", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--solo-taratura", action="store_true")
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
m = pd.read_csv(Q / "capsule_master.csv"); m["stato"] = m["defect_type"].fillna("buona")
percorso = {p.stem: p for p in Path(a.foto_dir).rglob("*.jpg")}
LOTTI = {"20260728_giallo": ("28/7", a.bolle_28)}
if not a.solo_taratura:
    if not a.bolle_38:
        raise SystemExit("serve --bolle-38 (le bolle del 3/8 disegnate da Andrea)")
    LOTTI["20260803_giallo"] = ("3/8", a.bolle_38)


def apri(f):
    return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(Image.open(percorso[f])).convert("RGB")), cv2.COLOR_RGB2BGR)


def bolle_a_mano(export, batch):
    """capsule_id -> (lista di ellissi in px della foto) dalle bolle di CVAT, assegnate ai riquadri del master"""
    out = {}
    for rec in BM.parse_export(export):
        f = Path(rec["name"]).stem
        g = m[(m["image_id"] == f) & (m["batch"] == batch)]
        if g.empty:
            continue
        W, H = rec["width"], rec["height"]
        bx = [((r.bbox_x - r.bbox_w / 2) * W, (r.bbox_y - r.bbox_h / 2) * H, (r.bbox_x + r.bbox_w / 2) * W, (r.bbox_y + r.bbox_h / 2) * H) for r in g.itertuples()]
        for i, bl in BM.assign_bubbles(bx, rec["bubbles"], lambda s: None, f).items():
            out[g.iloc[i]["capsule_id"]] = (bl, (W, H))
    return out


def hough(c, R=133):
    """bolla2.py del 13/10: cerchio con raggio 0,25-0,62 R vicino al centro, bordo con il gradiente radiale piu' netto"""
    ang = np.linspace(0, 2 * np.pi, 120, endpoint=False)
    g = cv2.createCLAHE(2.0, (8, 8)).apply(cv2.cvtColor(c, cv2.COLOR_BGR2GRAY)); gb = cv2.GaussianBlur(g, (5, 5), 1.5)
    gx = cv2.Sobel(gb, cv2.CV_32F, 1, 0); gy = cv2.Sobel(gb, cv2.CV_32F, 0, 1)
    cs = cv2.HoughCircles(gb, cv2.HOUGH_GRADIENT, dp=1.2, minDist=10, param1=50, param2=18, minRadius=int(0.25 * R), maxRadius=int(0.62 * R))
    best = None
    if cs is not None:
        for x, y, r in cs[0][:30]:
            if np.hypot(x - 160, y - 160) > 0.45 * R:
                continue
            xs = np.clip((x + r * np.cos(ang)).astype(int), 0, 319); ys = np.clip((y + r * np.sin(ang)).astype(int), 0, 319)
            sc = np.median(np.abs(gx[ys, xs] * np.cos(ang) + gy[ys, xs] * np.sin(ang)))
            if best is None or sc > best[3]:
                best = (x, y, r, sc)
    return best


import torch, seg_lib as L
unet = L.UNet(); unet.load_state_dict(torch.load(a.unet, map_location="cpu")); unet.eval()
seg = {"B-SEG": S.Bolla(a.pesi_seg, tta=True)}
if a.pesi_seg2:
    seg["B-SEG-tutte349"] = S.Bolla(a.pesi_seg2, tta=True)

righe = []
for batch, (lotto, export) in LOTTI.items():
    mano = bolle_a_mano(export, batch)
    for f, g in m[m["batch"] == batch].groupby("image_id"):
        img = apri(f); H, W = img.shape[:2]
        tutte = [(0, 1.0, (r.bbox_x - r.bbox_w / 2, r.bbox_y - r.bbox_h / 2, r.bbox_x + r.bbox_w / 2, r.bbox_y + r.bbox_h / 2)) for r in g.itertuples()]
        scala = S.scala_foto(tutte, W, H)
        buone = g[(g["stato"] == "buona") & g["weight_g"].notna()]
        crops, crops160, info = [], [], []
        for r in buone.itertuples():
            b = (r.bbox_x - r.bbox_w / 2, r.bbox_y - r.bbox_h / 2, r.bbox_x + r.bbox_w / 2, r.bbox_y + r.bbox_h / 2)
            cr, side, ox, oy = S.ritaglio(img, b); crops.append(cr); crops160.append(S.ritaglio(img, b, 160)[0]); info.append((r, side, ox, oy))
        if not crops:
            continue
        mis = {k: s.misura(crops) for k, s in seg.items()}
        prob = L.predict(unet, np.stack(crops160))
        for j, (r, side, ox, oy) in enumerate(info):
            k = 320 / side
            riga = dict(lotto=lotto, image_id=f, capsule_id=r.capsule_id, peso_g=r.weight_g, sottopeso=r.weight_bin == "sottopeso", scala=scala)
            maschere = {}
            for nome, mm in mis.items():
                area, msk, cb = mm[j]; riga[nome] = S.bolla_da_area(area, side, scala); maschere[nome] = msk
            mu = L.mask_from_prob(prob[j]); area = (prob[j] * cv2.dilate(mu, np.ones((5, 5), np.uint8))).sum()
            riga["B-UNET"] = math.sqrt(area / math.pi) * side / L.IN / scala
            maschere["B-UNET"] = cv2.resize(mu, (320, 320), interpolation=cv2.INTER_NEAREST) > 0
            h = hough(crops[j])
            riga["B-HOUGH"] = (h[2] / k) / scala if h else np.nan
            if h:
                mh = np.zeros((320, 320), np.uint8); cv2.circle(mh, (int(h[0]), int(h[1])), int(h[2]), 1, -1); maschere["B-HOUGH"] = mh > 0
            if r.capsule_id in mano:
                bl, (Wc, Hc) = mano[r.capsule_id]
                sx, sy = W / Wc, H / Hc                              # export e foto raddrizzata hanno la stessa misura
                area = sum(math.pi * q[2] * q[3] * sx * sy for q in bl)
                riga["B-MANO"] = math.sqrt(area / math.pi) / scala
                big = max(bl, key=lambda q: q[2] * q[3]); me = np.zeros((320, 320), np.uint8)
                cv2.ellipse(me, (int((big[0] * sx - ox) * k), int((big[1] * sy - oy) * k)), (int(big[2] * sx * k), int(big[3] * sy * k)), big[4], 0, 360, 1, -1)
                for nome, mk in maschere.items():
                    inter = (mk & (me > 0)).sum(); uni = (mk | (me > 0)).sum(); riga[f"IoU_{nome}"] = inter / uni if uni else np.nan
            righe.append(riga)
    print(lotto, "fatto", flush=True)
T = pd.DataFrame(righe); T.to_csv(OUT / "bolle_misure.csv", index=False)


def auc(y, s):
    y = np.asarray(y, bool); s = np.asarray(s, float); ok = np.isfinite(s); y, s = y[ok], s[ok]
    r = pd.Series(s).rank().values; n1 = y.sum(); n0 = len(y) - n1
    return (r[y].sum() - n1 * (n1 + 1) / 2) / (n1 * n0) if n1 and n0 else np.nan


MIS = [c for c in ("B-MANO", "B-SEG", "B-SEG-tutte349", "B-UNET", "B-HOUGH") if c in T]
rep = []; pr = rep.append
pr("== Accordo con la bolla disegnata a mano (correlazione del raggio, IoU mediana con l'ellisse principale)")
for lotto, g in T.groupby("lotto", sort=False):
    for c in MIS[1:]:
        ok = g[["B-MANO", c]].dropna() if "B-MANO" in g else pd.DataFrame()
        r_ = np.corrcoef(ok["B-MANO"], ok[c])[0, 1] if len(ok) > 2 else np.nan
        pr(f"  {lotto:5s} {c:15s} n={len(ok):3d}  r {r_:.3f}  IoU mediana {g.get(f'IoU_{c}', pd.Series(dtype=float)).median():.3f}  bolla trovata {g[c].notna().mean():.0%}")

g28 = T[T.lotto == "28/7"]; peso_medio = g28["peso_g"].mean()
FORME = {"P-RETTA": lambda x, k=1: x, "P-AREA": lambda x, k=2: x ** 2}
res = []
pr("\n== Peso: taratura sul 28/7 (una foto esclusa alla volta) e test sul 3/8 (retta del 28/7 invariata)")
for c in MIS:
    t28 = g28[g28[c].notna()]
    # esponente di P-ESP stimato sul 28/7 (griglia 0,5-6)
    ks = np.arange(0.5, 6.01, 0.05)
    k_best = ks[np.argmin([np.sum((np.polyval(np.polyfit(t28[c] ** k, t28["peso_g"], 1), t28[c] ** k) - t28["peso_g"]) ** 2) for k in ks])]
    for forma, trasf in (("P-RETTA", lambda x: x), ("P-AREA", lambda x: x ** 2), ("P-ESP", lambda x: x ** k_best)):
        y = t28["peso_g"].values; p = np.zeros(len(t28))
        for iid in t28["image_id"].unique():
            te = (t28["image_id"] == iid).values
            sl, it = np.polyfit(trasf(t28.loc[~te, c]), y[~te], 1); p[te] = it + sl * trasf(t28.loc[te, c])
        sl, it = np.polyfit(trasf(t28[c]), y, 1)
        riga = dict(misura=c, forma=forma, k=round(float(k_best), 2) if forma == "P-ESP" else None, a=round(it, 3), b=round(sl, 3),
                    err_28=round(float(np.abs(p - y).mean()), 4), err_28_costante=round(float(np.abs(y - y.mean()).mean()), 4),
                    auc_28=round(float(auc(t28["sottopeso"], -p)), 3))
        if "3/8" in set(T.lotto):
            g = T[(T.lotto == "3/8") & T[c].notna()]; yy = g["peso_g"].values; q = it + sl * trasf(g[c]).values
            riga.update(n_38=len(g), err_38=round(float(np.abs(q - yy).mean()), 4), err_38_peso_medio=round(float(np.abs(peso_medio - yy).mean()), 4),
                        scarto_38=round(float(np.mean(q - yy)), 4), auc_38=round(float(auc(g["sottopeso"], -q)), 3),
                        r_38=round(float(np.corrcoef(g[c], yy)[0, 1]), 3))
            if forma == "P-RETTA":                         # P-RIT3
                rng = np.random.default_rng(20261105); e, e0 = [], []
                for _ in range(2000):
                    idx = rng.choice(len(g), 3, replace=False); resto = np.setdiff1d(np.arange(len(g)), idx)
                    shift = np.mean(yy[idx] - q[idx]); e.append(np.abs(q[resto] + shift - yy[resto]).mean()); e0.append(np.abs(yy[idx].mean() - yy[resto]).mean())
                riga.update(err_38_rit3=round(float(np.mean(e)), 4), err_38_solo3pesate=round(float(np.mean(e0)), 4))
        res.append(riga)
        pr("  " + "  ".join(f"{k}={v}" for k, v in riga.items() if v is not None))

pr("\n== Classi di aria (quota d'aria = 100 x bolla^2): sottopeso (< 5,60 g) per classe")
ter28 = {}
for c in MIS:
    t = g28[g28[c].notna()]; ter28[c] = np.percentile(100 * t[c] ** 2, [100 / 3, 200 / 3])
for lotto, gg in T.groupby("lotto", sort=False):
    for c in MIS:
        g = gg[gg[c].notna()].copy(); g["aria"] = 100 * g[c] ** 2; g["sotto"] = g["peso_g"] < 5.60
        for nome, soglie in (("terzili del lotto", np.percentile(g["aria"], [100 / 3, 200 / 3])), ("soglie del 28/7", ter28[c])):
            cl = np.digitize(g["aria"], soglie); n_s = int(g["sotto"].sum())
            pr(f"  {lotto:5s} {c:15s} {nome:17s} sottopeso in 'molta' {int((g['sotto'] & (cl == 2)).sum())}/{n_s}  AUC {auc(g['sotto'], g['aria']):.2f}")
pd.DataFrame(res).to_csv(OUT / "peso_confronti.csv", index=False)
(OUT / "peso_riepilogo.txt").write_text("\n".join(rep) + "\n", encoding="utf-8"); print("\n".join(rep))
