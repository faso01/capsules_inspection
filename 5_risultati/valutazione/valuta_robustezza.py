# -*- coding: utf-8 -*-
"""Prove di robustezza del test fisso (protocollo 7.2, 7.2 bis, modifica 8, modifica 11). Misure, non decisioni.
Modelli A = braccio R (3 seed + insieme con la fusione del programma), punteggio di stato di C-YOLO sui propri riquadri
abbinati ai riquadri veri (IoU >= 0,5, abbinamento ungherese), p = (rotta + vuota) / somma, soglia 0,5.
Prove:
  T1  15/10 (22 foto): guadagni dei canali R x (1 + 0,08k), B x (1 - 0,08k), k = -2..+2, su sRGB a piena risoluzione;
      FLUX R1: luce calda, neutra, fredda (66 immagini).
  T2  13/10 (11 foto): FLUX R2 (pozza tolta attorno alle rotte, macchia accanto alle buone; componi.py --accorda).
      La gemella classica non e' stata fatta (modifica 11).
  T3  3/8 (15 foto): FLUX R3 (esposizione corretta, modifica 6) e gemella classica (segmentazione + bianco vero).
      Modifica 8: riconoscimento su tutte le capsule; stato solo su buone e vuote, confronto con il 3/8 originale sulle
      stesse buone e vuote.
  T4  tutto il test interno (61 foto), alla scala che vede il modello (lato lungo 640 px, INTER_AREA): sfocatura
      gaussiana sigma 1, 2, 4 px; rumore gaussiano sigma 5, 10, 20 (seme fisso per foto); JPEG qualita' 50, 30, 10;
      luminosita' x0,6 x0,8 x1,2 x1,4. Il riferimento di T4 e' la stessa foto a 640 px senza trasformazione.
Per R1 e R3 FLUX: risultati su tutte le immagini, sulle sole immagini accettate dal filtro (filtro_tf_v2.csv) e, come
controllo (protocollo 7.2), sulle sole capsule dei campioni alla cieca confermate da Andrea (confermate_R1_R3.csv).
Il filtro usa il modello R seed 0, cioe' uno dei modelli misurati: sul riconoscimento la misura principale e' su tutte
le immagini (modifica 11).
Misure per prova x condizione x seed: capsule non trovate, riquadri in piu', rotte perse, vuote perse, buone scartate
(a 0,5, una difettosa non trovata e' persa), AUC media dentro le sessioni, mediana di p di buone, rotte e vuote e il suo
spostamento rispetto alla foto di riferimento sulle stesse capsule.
Scrive robustezza_misure.csv (una riga per prova/condizione/sottoinsieme/seed) e robustezza_capsule.csv (p di ogni
capsula in ogni condizione).
Uso: python valuta_robustezza.py --foto-dir <foto del test> --runs-yolo <runs> --etichette etichette_test.csv
     --r1 <R1/intere> --r2 <R2/composte> --r3 <R3 corrette> --r3-classico <R3 classico/intere> --filtro filtro_tf_v2.csv
     --out <cartella> [--solo-foto N] [--insieme test_interno|addestramento]"""
import argparse, sys, time, zlib
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score

Q = Path(__file__).resolve().parent; sys.path.insert(0, str(Q))
import solo_yolo_copia as S

ap = argparse.ArgumentParser()
ap.add_argument("--foto-dir", required=True); ap.add_argument("--runs-yolo", required=True)
ap.add_argument("--etichette", required=True); ap.add_argument("--split", default=str(Q / "split.csv"))
ap.add_argument("--r1", default=""); ap.add_argument("--r2", default=""); ap.add_argument("--r3", default="")
ap.add_argument("--r3-classico", default=""); ap.add_argument("--filtro", default="")
ap.add_argument("--out", required=True); ap.add_argument("--solo-foto", type=int, default=0)
ap.add_argument("--insieme", default="test_interno", help="addestramento solo per il collaudo")
ap.add_argument("--prove", nargs="*", default=["T1", "T2", "T3", "T4"])
ap.add_argument("--sessioni", nargs=3, default=["bianco_20261015", "bianco_20261013", "20260803_giallo"],
                help="sessioni di T1, T2, T3 (altre solo per il collaudo su addestramento)")
ap.add_argument("--confermate", default="", help="confermate_R1_R3.csv: capsule dei campioni alla cieca confermate da Andrea")
ap.add_argument("--elenco", action="store_true", help="conta le immagini trovate per prova e condizione, senza predire")
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)

split = pd.read_csv(a.split); SESS = dict(zip(split["foto"], split["sessione"]))
lab = pd.read_csv(a.etichette); lab["stato"] = lab["defect_type"].fillna("buona")
fotos = set(split.loc[split["insieme"] == a.insieme, "foto"]); lab = lab[lab["image_id"].isin(fotos)]
VERI = {f: g.reset_index(drop=True) for f, g in lab.groupby("image_id")}
percorso = {p.stem: p for p in Path(a.foto_dir).rglob("*.jpg")}
filtro = {}
if a.filtro:
    ft = pd.read_csv(a.filtro); filtro = dict(zip(ft["immagine"], ft["accettata"]))
CONF = {}
if a.confermate:
    cf = pd.read_csv(a.confermate); CONF = {(r.immagine, r.capsule_id): int(r.confermata) for r in cf.itertuples()}


def sessione_foto(sess):
    f = sorted(f for f in VERI if SESS.get(f) == sess)
    return f[: a.solo_foto] if a.solo_foto else f


def apri(p):
    return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB")), cv2.COLOR_RGB2BGR)


def a640(im):
    h, w = im.shape[:2]; s = 640 / max(h, w)
    return cv2.resize(im, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA)


def guadagno(im, k):
    x = im.astype(np.float32); x[..., 2] *= 1 + 0.08 * k; x[..., 0] *= 1 - 0.08 * k   # BGR: 2 = rosso, 0 = blu
    return np.clip(x, 0, 255).astype(np.uint8)


def sfoca(im, s):
    return cv2.GaussianBlur(im, (0, 0), s)


def rumore(im, s, seme):
    r = np.random.default_rng(seme).normal(0, s, im.shape)
    return np.clip(im.astype(np.float32) + r, 0, 255).astype(np.uint8)


def jpeg(im, q):
    ok, b = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, q]); return cv2.imdecode(b, cv2.IMREAD_COLOR)


def luce(im, f):
    return np.clip(im.astype(np.float32) * f, 0, 255).astype(np.uint8)


# ---------- elenco delle immagini: (prova, condizione, foto originale, nome immagine, funzione che la produce) ----------
voci = []
if "T1" in a.prove:
    for f in sessione_foto(a.sessioni[0]):
        for k in (-2, -1, 0, 1, 2):
            voci.append(("T1", "originale" if k == 0 else f"classica_k{k:+d}", f, f"{f}__k{k:+d}", lambda f=f, k=k: guadagno(apri(percorso[f]), k)))
        if a.r1:
            for lu in ("calda", "neutra", "fredda"):
                n = f"{f}__luce_{lu}_bianco"; p = Path(a.r1) / f"{n}.jpg"
                if p.exists():
                    voci.append(("T1", f"FLUX_{lu}", f, n, lambda p=p: apri(p)))
if "T2" in a.prove:
    for f in sessione_foto(a.sessioni[1]):
        voci.append(("T2", "originale", f, f, lambda f=f: apri(percorso[f])))
        p = Path(a.r2) / f"{f}__R2.jpg" if a.r2 else None
        if p is not None and p.exists():
            voci.append(("T2", "FLUX_R2", f, p.stem, lambda p=p: apri(p)))
if "T3" in a.prove:
    for f in sessione_foto(a.sessioni[2]):
        voci.append(("T3", "originale", f, f, lambda f=f: apri(percorso[f])))
        for cond, d in (("FLUX_R3", a.r3), ("classica_R3", a.r3_classico)):
            p = Path(d) / f"{f}__bianco_28-10.jpg" if d else None
            if p is None or not p.exists():
                p = next(Path(d).glob(f"{f}__*.jpg"), None) if d else None
            if p is not None:
                voci.append(("T3", cond, f, p.stem, lambda p=p: apri(p)))
if "T4" in a.prove:
    tutte = sorted(VERI)[: a.solo_foto] if a.solo_foto else sorted(VERI)
    T4 = [("originale_640", lambda im, f: im)]
    T4 += [(f"sfocatura_{s}", lambda im, f, s=s: sfoca(im, s)) for s in (1, 2, 4)]
    T4 += [(f"rumore_{s}", lambda im, f, s=s: rumore(im, s, zlib.crc32(f.encode()) + s)) for s in (5, 10, 20)]
    T4 += [(f"jpeg_{q}", lambda im, f, q=q: jpeg(im, q)) for q in (50, 30, 10)]
    T4 += [(f"luminosita_{x:+d}%", lambda im, f, x=x: luce(im, 1 + x / 100)) for x in (-40, -20, 20, 40)]
    for f in tutte:
        for cond, fn in T4:
            voci.append(("T4", cond, f, f"{f}__{cond}", lambda f=f, fn=fn: fn(a640(apri(percorso[f])), f)))
print(len(voci), "immagini da predire", flush=True)
if a.elenco:
    print(pd.DataFrame([v[:3] for v in voci], columns=["prova", "condizione", "foto"]).groupby(["prova", "condizione"], sort=False)
          .agg(immagini=("foto", "size"), foto=("foto", "nunique")).to_string())
    if filtro:
        print("accettate dal filtro:", {c: sum(filtro.get(v[3], True) for v in voci if v[1] == c) for c in ("FLUX_calda", "FLUX_neutra", "FLUX_fredda", "FLUX_R3")})
    sys.exit()

# ---------- predizioni ----------
pesi = [Path(a.runs_yolo) / f"R__s{s}" / "weights" / "last.pt" for s in range(3)]
modelli = {str(s): S.Rilevatore([p]) for s, p in enumerate(pesi)}; modelli["ins"] = S.Rilevatore(pesi)


def iou(u, v):
    ix = max(0.0, min(u[2], v[2]) - max(u[0], v[0])); iy = max(0.0, min(u[3], v[3]) - max(u[1], v[1]))
    i = ix * iy; un = (u[2] - u[0]) * (u[3] - u[1]) + (v[2] - v[0]) * (v[3] - v[1]) - i
    return i / un if un > 0 else 0.0


def p_dif(s):
    s = np.asarray(s, float); return float((s[1] + s[2]) / max(s.sum(), 1e-9))


righe = []; t0 = time.time()
for i, (prova, cond, f, nome, fn) in enumerate(voci):
    im = fn(); g = VERI[f]
    veri = list(zip(g["bbox_x"] - g["bbox_w"] / 2, g["bbox_y"] - g["bbox_h"] / 2, g["bbox_x"] + g["bbox_w"] / 2, g["bbox_y"] + g["bbox_h"] / 2))
    for s, R in modelli.items():
        pred = R.predici(im); m = {}
        if pred:
            I = np.array([[iou(v, b[2]) for b in pred] for v in veri]); ri, ci = linear_sum_assignment(-I)
            m = {r: c for r, c in zip(ri, ci) if I[r, c] >= 0.5}
        for r, c in enumerate(g.itertuples()):
            righe.append(dict(prova=prova, condizione=cond, foto=f, immagine=nome, seed=s, capsule_id=c.capsule_id, stato=c.stato,
                              sessione=SESS[f], filtro=filtro.get(nome, True), confermata=CONF.get((nome, c.capsule_id), np.nan), p=p_dif(pred[m[r]][3]) if r in m else np.nan,
                              in_piu_foto=len(pred) - len(m)))
    if (i + 1) % 50 == 0:
        print(f"  {i + 1}/{len(voci)} ({time.time() - t0:.0f} s)", flush=True)
C = pd.DataFrame(righe); C.to_csv(OUT / "robustezza_capsule.csv", index=False)

# ---------- misure ----------
RIF = {"T1": "originale", "T2": "originale", "T3": "originale", "T4": "originale_640"}


def misure(v, rif, solo_bv):
    """v, rif: righe per capsula (stesse capsule) di una condizione e del riferimento"""
    out = {}
    im = v.drop_duplicates("immagine")
    out["immagini"] = len(im); out["capsule"] = len(v)
    out["non_trovate"] = int(v["p"].isna().sum()); out["in_piu"] = int(im["in_piu_foto"].sum())
    stati = ("buona", "vuota") if solo_bv else ("buona", "rotta_tagliata", "vuota")
    w = v[v["stato"].isin(stati)]; dif = w["stato"] != "buona"
    out["rotte_perse"] = None if solo_bv else int(((w["stato"] == "rotta_tagliata") & ~(w["p"] >= 0.5)).sum())
    out["vuote_perse"] = int(((w["stato"] == "vuota") & ~(w["p"] >= 0.5)).sum())
    out["buone_scartate"] = int(((w["stato"] == "buona") & (w["p"] >= 0.5)).sum())
    aucs = [roc_auc_score(g["stato"] != "buona", g["p"]) for _, g in w[w["p"].notna()].groupby("sessione") if (g["stato"] != "buona").nunique() == 2]
    out["auc_media"] = round(float(np.mean(aucs)), 4) if aucs else None
    r = rif.set_index("capsule_id")["p"]
    for st, nm in (("buona", "buone"), ("rotta_tagliata", "rotte"), ("vuota", "vuote")):
        if st not in stati:
            continue
        x = w[w["stato"] == st]
        if not len(x):
            continue
        out[f"mediana_p_{nm}"] = round(float(x["p"].median()), 4) if x["p"].notna().any() else None
        y = r.reindex(x["capsule_id"])
        out[f"mediana_p_{nm}_rif"] = round(float(y.median()), 4) if y.notna().any() else None
        if out[f"mediana_p_{nm}"] is not None and out[f"mediana_p_{nm}_rif"] is not None:
            out[f"spostamento_{nm}"] = round(out[f"mediana_p_{nm}"] - out[f"mediana_p_{nm}_rif"], 4)
    return out


tab = []
for (prova, cond), g in C.groupby(["prova", "condizione"], sort=False):
    flux = g["condizione"].iloc[0] in ("FLUX_calda", "FLUX_neutra", "FLUX_fredda", "FLUX_R3")
    for sotto in (("tutte", "filtrate") + (("confermate",) if CONF else ())) if flux else ("tutte",):
        gg = g if sotto == "tutte" else g[g["filtro"]] if sotto == "filtrate" else g[g["confermata"] == 1]
        if not len(gg):
            continue
        for s, v in gg.groupby("seed", sort=False):
            rif = C[(C["prova"] == prova) & (C["condizione"] == RIF[prova]) & (C["seed"] == s)]
            rif = rif[rif["capsule_id"].isin(v["capsule_id"])]
            solo_bv = prova == "T3" and cond != "originale"
            riga = dict(prova=prova, condizione=cond, sottoinsieme=sotto, seed=s, **misure(v, rif, solo_bv))
            tab.append(riga)
            if prova == "T3" and cond != "originale":   # modifica 8, punto 3: il 3/8 originale sulle stesse buone e vuote
                tab.append(dict(prova=prova, condizione=f"originale (stesse buone e vuote di {cond})", sottoinsieme=sotto, seed=s,
                                **misure(rif, rif, True)))
M = pd.DataFrame(tab); M.to_csv(OUT / "robustezza_misure.csv", index=False)
print(f"scritto {OUT}: {len(C)} righe per capsula, {len(M)} righe di misure ({time.time() - t0:.0f} s)")
