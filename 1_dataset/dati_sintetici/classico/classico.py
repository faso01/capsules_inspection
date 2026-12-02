# -*- coding: utf-8 -*-
"""Gemelle classiche delle immagini FLUX del test fisso (protocollo, modifica 1, 5/11/2026). Nessun modello generativo:
le capsule sono quelle vere, ritagliate con le maschere di SAM 2 (segmenta.py).
  G1   14/10 gialle: capsule incollate nella stessa posizione sul telo verde vero (foto del telo vuoto del 23/7);
       variante calda = stessa immagine con la temperatura del colore calda
  G2a  le foto di addestramento portate sul bianco da FLUX il 28/10: capsule incollate sul bianco vero
       (foglio del 14/10 con le capsule cancellate)
  G2b  verdi del 27/7 e dell'11/9 sul bianco vero, con temperatura calda e fredda
  G3   verdi del 27/7 e dell'11/9: solo la temperatura del colore, calda e fredda
  R3   3/8 sul bianco vero (robustezza, mai in addestramento)
  G4   al posto di ogni capsula buona del piano, una capsula vera segmentata dello stato richiesto (rotte blu dall'11/9
       blu, rotte verdi dall'11/9 verdi, rotte gialle prima dal 31/8 e poi dal 14/10, vuote dall'11/9 verdi), scalata
       al riquadro; la buona sotto si cancella prima con un inpainting locale. Con --escludi si saltano i lavori
       scartati al controllo, come in componi.py di FLUX.
Temperatura: calda = rosso x 1,12 e blu x 0,88; fredda = rosso x 0,88 e blu x 1,12.
Le immagini intere si salvano alla stessa misura delle gemelle FLUX (risoluzione di Kontext); G4 a piena risoluzione.
Uso: python classico.py --gruppo G1 --foto-dir <orig> --maschere <maschere> --piano piano.csv --capsule capsule_master.csv --out <uscite>"""
import argparse, json, random
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

ap = argparse.ArgumentParser()
ap.add_argument("--gruppo", required=True, choices=["G1", "G2a", "G2b", "G3", "G4", "R3"])
ap.add_argument("--foto-dir", required=True); ap.add_argument("--maschere", required=True)
ap.add_argument("--piano", required=True); ap.add_argument("--capsule", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--g2a", default=str(Path(__file__).with_name("g2a_foto.txt")), help="foto di G2a (FLUX del 28/10 accettate)")
ap.add_argument("--escludi", default=""); ap.add_argument("--solo", type=int, default=0)
a = ap.parse_args()
SEED = 20261105
GUADAGNI = {"calda": (1.12, 1.0, 0.88), "fredda": (0.88, 1.0, 1.12)}
TELO_VUOTO = "img_20260723_164607"
RISOLUZIONI = [(672, 1568), (688, 1504), (720, 1456), (752, 1392), (800, 1328), (832, 1248), (880, 1184), (944, 1104),
               (1024, 1024), (1104, 944), (1184, 880), (1248, 832), (1328, 800), (1392, 752), (1456, 720), (1504, 688), (1568, 672)]

foto_path = {p.stem: p for p in Path(a.foto_dir).rglob("*.jpg")}
cap = pd.read_csv(a.capsule); cap["stato"] = cap["defect_type"].fillna("buona")
piano = pd.read_csv(a.piano, dtype=str).fillna("")
out = Path(a.out)


def apri(f):
    return np.asarray(ImageOps.exif_transpose(Image.open(foto_path[f])).convert("RGB"))


def misura_kontext(W, H):
    return min(RISOLUZIONI, key=lambda wh: abs(W / H - wh[0] / wh[1]))


def maschere(f):
    info = json.loads((Path(a.maschere) / f"{f}.json").read_text())
    z = np.load(Path(a.maschere) / f"{f}.npz")
    res = {}
    for cid, v in info["capsule"].items():
        h, w = v["forma"]
        res[cid] = (v["finestra"], np.unpackbits(z[cid])[: h * w].reshape(h, w).astype(bool))
    return res


def alfa(mask, raggio=2.0):
    m = cv2.dilate(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=2).astype(np.float32)
    return cv2.GaussianBlur(m, (0, 0), raggio)[..., None]


def incolla(fondo, img, mk):
    """Le capsule di img (maschere mk) sopra fondo, stessa posizione."""
    o = fondo.astype(np.float32).copy()
    for (X0, Y0, X1, Y1), m in mk.values():
        al = alfa(m)
        o[Y0:Y1, X0:X1] = o[Y0:Y1, X0:X1] * (1 - al) + img[Y0:Y1, X0:X1] * al
    return o


def temperatura(x, quale):
    return np.clip(x * np.array(GUADAGNI[quale], dtype=np.float32), 0, 255) if quale else x


def adatta(fondo, W, H):
    """Il fondo alla misura e all'orientamento della foto."""
    if (fondo.shape[1] > fondo.shape[0]) != (W > H):
        fondo = np.rot90(fondo).copy()
    return cv2.resize(fondo, (W, H), interpolation=cv2.INTER_AREA)


_bianchi = []
def fondi_bianchi():
    """Fogli bianchi puliti dal 14/10: si cancellano le capsule (inpainting), poi si tiene solo l'andamento della luce
    del foglio (filtro mediano largo a 1/16 di risoluzione: via pozze, ombre e residui) e si aggiunge una grana leggera.
    Il 5/11, alla prima prova, il fondo senza questo passaggio conservava pozze e ombre a forma di capsula: corretto
    prima di qualsiasi addestramento."""
    if not _bianchi:
        cache = out / "_fondi"; cache.mkdir(parents=True, exist_ok=True)
        for k, f in enumerate(sorted(cap.loc[cap["batch"] == "bianco_20261014", "image_id"].unique())):
            c = cache / f"bianco_pulito_{f}.png"
            if not c.exists():
                img = apri(f); H, W = img.shape[:2]
                buco = np.zeros((H, W), np.uint8)
                for (X0, Y0, X1, Y1), m in maschere(f).values():
                    buco[Y0:Y1, X0:X1] |= m.astype(np.uint8)
                w16, h16 = W // 16, H // 16
                s = cv2.inpaint(cv2.resize(img, (w16, h16), interpolation=cv2.INTER_AREA),
                                cv2.dilate(cv2.resize(buco, (w16, h16), interpolation=cv2.INTER_NEAREST), np.ones((7, 7), np.uint8)), 9, cv2.INPAINT_TELEA)
                s = cv2.GaussianBlur(cv2.medianBlur(s, 45), (0, 0), 6)
                big = cv2.resize(s, (W, H), interpolation=cv2.INTER_CUBIC).astype(np.float32)
                big += np.random.default_rng(SEED + k).normal(0, 1.5, big.shape).astype(np.float32)
                Image.fromarray(np.clip(big, 0, 255).astype(np.uint8)).save(c)
            _bianchi.append(np.asarray(Image.open(c).convert("RGB")))
    return _bianchi


def salva_intera(arr, f, variante):
    H, W = arr.shape[:2]
    d = out / ("robustezza" if a.gruppo == "R3" else "addestramento") / a.gruppo / "intere"; d.mkdir(parents=True, exist_ok=True)
    Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8)).resize(misura_kontext(W, H), Image.LANCZOS).save(d / f"{f}__{variante}.jpg", quality=95)


def righe(gruppo):
    return piano[piano["gruppo"] == gruppo]


if a.gruppo in ("G1", "G2b", "G3", "R3"):
    rr = righe(a.gruppo)
    lavori = list(rr[["foto", "variante"]].itertuples(index=False))
    if a.solo: lavori = lavori[: a.solo]
    verde = apri(TELO_VUOTO) if a.gruppo == "G1" else None
    tutte = sorted(rr["foto"].unique())
    for f, variante in lavori:
        img = apri(f).astype(np.float32); H, W = img.shape[:2]
        if a.gruppo == "G3":
            arr = temperatura(img, variante.split("_")[1])
        else:
            if a.gruppo == "G1":
                fondo = adatta(verde, W, H)
            else:
                b = fondi_bianchi(); fondo = adatta(b[tutte.index(f) % len(b)], W, H)
            arr = incolla(fondo, img, maschere(f))
            if variante in ("verde_calda", "bianco_calda", "bianco_fredda"):
                arr = temperatura(arr, variante.split("_")[1])
        salva_intera(arr, f, variante)
        print(a.gruppo, f, variante, flush=True)

elif a.gruppo == "G2a":
    lista = [l.strip() for l in Path(a.g2a).read_text().split() if l.strip()]
    if a.solo: lista = lista[: a.solo]
    b = fondi_bianchi()
    for i, f in enumerate(lista):
        img = apri(f).astype(np.float32); H, W = img.shape[:2]
        salva_intera(incolla(adatta(b[i % len(b)], W, H), img, maschere(f)), f, "bianco_28-10")
        print("G2a", f, flush=True)

else:   # G4
    rr = righe("G4")
    esclusi = set(pd.read_csv(a.escludi)["lavoro"]) if a.escludi else set()
    # donatori: capsule vere dello stato richiesto, per colore
    def pool(batch, stato):
        return [(r.image_id, r.capsule_id) for r in cap[(cap["batch"].isin(batch)) & (cap["stato"] == stato)].sort_values("capsule_id").itertuples()]
    rng = random.Random(SEED)
    P = {("blu", "rotta"): pool(["20260911_blu"], "rotta_tagliata"),
         ("verde", "rotta"): pool(["20260911_verde"], "rotta_tagliata"),
         ("giallo", "rotta"): pool(["20260831_giallo"], "rotta_tagliata") + pool(["bianco_20261014"], "rotta_tagliata"),
         ("vuota",): pool(["20260911_verde"], "vuota")}
    for k in P:
        if k != ("giallo", "rotta"):            # le gialle rotte restano in ordine: prima il 31/8, poi il 14/10
            rng.shuffle(P[k])
    contatore = {k: 0 for k in P}
    colore = dict(zip(cap["capsule_id"], cap["color"]))
    assegna = {}
    for r in rr.itertuples(index=False):        # stesso ordine del piano: assegnazione riproducibile
        k = ("vuota",) if r.richiesta == "vuota" else (colore[r.capsule_id], "rotta")
        assegna[r.lavoro] = (P[k][contatore[k] % len(P[k])], random.Random(SEED + int(r.lavoro[1:])).randrange(8))
        contatore[k] += 1
    cache_mk = {}
    def mk_di(f):
        if f not in cache_mk: cache_mk[f] = maschere(f)
        return cache_mk[f]
    base = out / "addestramento" / "G4"; (base / "composte").mkdir(parents=True, exist_ok=True)
    stati, donatori, n = [], [], 0
    for f, g in rr.groupby("foto"):
        if a.solo and n >= a.solo: break
        img = apri(f).astype(np.float32); H, W = img.shape[:2]
        mk = mk_di(f); cambi = {}
        for r in g.itertuples(index=False):
            if r.lavoro in esclusi: continue
            (X0, Y0, X1, Y1), m = mk[r.capsule_id]
            # 1) via la capsula buona: inpainting locale (finestra allargata) sulla maschera dilatata
            pad = int(0.6 * max(X1 - X0, Y1 - Y0))
            x0, y0, x1, y1 = max(0, X0 - pad), max(0, Y0 - pad), min(W, X1 + pad), min(H, Y1 + pad)
            buco = np.zeros((y1 - y0, x1 - x0), np.uint8); buco[Y0 - y0:Y1 - y0, X0 - x0:X1 - x0] = m
            buco = cv2.dilate(buco, np.ones((25, 25), np.uint8))
            reg = img[y0:y1, x0:x1].astype(np.uint8)
            s = 2
            pul = cv2.inpaint(cv2.resize(reg, ((x1 - x0) // s, (y1 - y0) // s)), cv2.resize(buco, ((x1 - x0) // s, (y1 - y0) // s), interpolation=cv2.INTER_NEAREST), 15, cv2.INPAINT_TELEA)
            pul = cv2.resize(pul, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC).astype(np.float32)
            al = cv2.GaussianBlur(buco.astype(np.float32), (0, 0), 3)[..., None]
            img[y0:y1, x0:x1] = img[y0:y1, x0:x1] * (1 - al) + pul * al
            # 2) la capsula donatrice, segmentata, scalata al riquadro della buona e centrata
            (df, dc), tr = assegna[r.lavoro]
            (DX0, DY0, DX1, DY1), dm = mk_di(df)[dc]
            dpix = apri(df)[DY0:DY1, DX0:DX1]
            dpix = np.rot90(dpix, tr % 4); dm = np.rot90(dm, tr % 4)
            if tr >= 4: dpix, dm = dpix[:, ::-1], dm[:, ::-1]
            tb = cap[cap["capsule_id"] == r.capsule_id].iloc[0]
            tw, th = tb.bbox_w * W, tb.bbox_h * H
            ys, xs = np.nonzero(dm); dw, dh = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
            sc = max(tw, th) * 0.92 / max(dw, dh)          # la capsula occupa circa il 92% del riquadro, come le vere
            nw, nh = max(2, int(dpix.shape[1] * sc)), max(2, int(dpix.shape[0] * sc))
            dpix = cv2.resize(np.ascontiguousarray(dpix), (nw, nh), interpolation=cv2.INTER_AREA).astype(np.float32)
            dm = cv2.resize(np.ascontiguousarray(dm.astype(np.uint8)), (nw, nh), interpolation=cv2.INTER_NEAREST).astype(bool)
            ys, xs = np.nonzero(dm); mcx, mcy = (xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2
            ox, oy = int(round(tb.bbox_x * W - mcx)), int(round(tb.bbox_y * H - mcy))
            ax0, ay0, ax1, ay1 = max(0, ox), max(0, oy), min(W, ox + nw), min(H, oy + nh)
            al = alfa(dm)[ay0 - oy:ay1 - oy, ax0 - ox:ax1 - ox]
            img[ay0:ay1, ax0:ax1] = img[ay0:ay1, ax0:ax1] * (1 - al) + dpix[ay0 - oy:ay1 - oy, ax0 - ox:ax1 - ox] * al
            cambi[r.capsule_id] = "rotta_tagliata" if r.richiesta == "rotta" else "vuota"
            donatori.append(dict(lavoro=r.lavoro, foto=f, capsule_id=r.capsule_id, richiesta=r.richiesta, donatore=dc, foto_donatore=df, trasformazione=tr))
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(base / "composte" / f"{f}__G4.jpg", quality=95)
        for c in cap[cap["image_id"] == f].itertuples():
            stati.append(dict(foto=f"{f}__G4", foto_originale=f, capsule_id=c.capsule_id, stato=cambi.get(c.capsule_id, c.stato),
                              modificata=c.capsule_id in cambi, bbox_x=c.bbox_x, bbox_y=c.bbox_y, bbox_w=c.bbox_w, bbox_h=c.bbox_h))
        n += 1
        print("G4", f, len(cambi), "capsule cambiate", flush=True)
    pd.DataFrame(stati).to_csv(base / "G4_stati.csv", index=False)
    pd.DataFrame(donatori).to_csv(base / "G4_donatori.csv", index=False)
print("fatto:", a.gruppo)
