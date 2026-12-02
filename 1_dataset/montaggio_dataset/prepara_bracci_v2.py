# -*- coding: utf-8 -*-
"""[v2, modifiche 4-6 del 7-9/11] Monta i cinque bracci di addestramento (protocollo, modifica 1, 7.1 ter) dalle coppie FLUX / classico.
Una coppia = la stessa foto di partenza con la stessa trasformazione richiesta, in versione FLUX e in versione classica:
  intere (G1, G2a, G2b, G3): chiave (foto, variante); entra se l'immagine FLUX e' accettata dal filtro (filtra_tf.py)
  G4: chiave = la foto; entra se almeno una modifica e' tenuta dal controllo di Andrea; le modifiche scartate si tolgono
      da TUTTE E DUE le versioni (si compongono qui con componi.py di FLUX e classico.py con lo stesso --escludi)
N = numero di coppie, uguale in tutti i bracci:
  R               le 103 foto reali
  R+COPIE         + per ogni coppia la foto reale di partenza (stesse etichette della foto vera)
  R+FLUX          + la versione FLUX di ogni coppia
  R+CLASSICO      + la versione classica di ogni coppia
  R+FLUX+CLASSICO + per ogni coppia una moneta (seed 20261105) sceglie FLUX o classico
Le immagini di G4 si riducono a meta' (1512x2016) in tutte e due le versioni: YOLO lavora comunque a 640 px.
Scrive in <out>: immagini/ e etichette/ (formato YOLO) delle sintetiche, coppie.csv, bracci.json (per ogni braccio la
lista delle immagini in piu': nome dell'immagine sintetica o "copia:<foto>"). Su giano monta_bracci.py le aggiunge al
dataset del test fisso e scrive le liste di addestramento.
Differenze della v2: G2b e G3 vengono dai job v2 (prompt *_v2; per le 3 foto con capsule vuote *_v2_vuota, tenute solo
se Andrea le ha giudicate buone una per una); le G2b e le G2a usate sono quelle con l'esposizione corretta (modifica 6);
la gemella classica di una v2 e' quella della stessa foto e della stessa variante di base (bianco_calda, ...).
Se la pilota non passa: --senza-g2b-g3 (G2b e G3 escono dai bracci, modifica 4).
Uso: python prepara_bracci_v2.py --flux <uscite FLUX del 5/11> --flux-v2 <uscite_v2> --g2b-esposte <esposizione/immagini/G2b>
     --g2a <esposizione/immagini/G2a> --classico <uscite classiche> --filtro filtro_tf_v2.csv --vuote-ok vuote_ok.csv
     --stati-g4-flux <G4_stati.csv di componi> --stati-g4-classico <G4_stati.csv di classico> --out bracci"""
import argparse, json, random, shutil
from pathlib import Path
import pandas as pd
from PIL import Image

Q = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--flux", required=True); ap.add_argument("--g2a", required=True); ap.add_argument("--classico", required=True)
ap.add_argument("--filtro", required=True); ap.add_argument("--stati-g4-flux", required=True); ap.add_argument("--stati-g4-classico", required=True)
ap.add_argument("--out", required=True)
ap.add_argument("--flux-v2", default=""); ap.add_argument("--g2b-esposte", default=""); ap.add_argument("--vuote-ok", default="")
ap.add_argument("--senza-g2b-g3", action="store_true")
a = ap.parse_args()
OUT = Path(a.out); (OUT / "immagini").mkdir(parents=True, exist_ok=True); (OUT / "etichette").mkdir(exist_ok=True)
m = pd.read_csv(Q / "capsule_master.csv"); m["stato"] = m["defect_type"].fillna("buona")
CL = {"buona": 0, "rotta_tagliata": 1, "vuota": 2}
filtro = pd.read_csv(a.filtro); acc = set(filtro.loc[filtro["accettata"], "immagine"])
F, C = Path(a.flux) / "addestramento", Path(a.classico) / "addestramento"


def etichetta(nome, righe):
    (OUT / "etichette" / f"{nome}.txt").write_text("".join(f"{CL[s]} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for s, x, y, w, h in righe))


def righe_vere(foto):
    return [(r.stato, r.bbox_x, r.bbox_y, r.bbox_w, r.bbox_h) for r in m[m["image_id"] == foto].itertuples()]


def copia(src, nome, meta=False):
    if meta:
        im = Image.open(src); im.resize((im.width // 2, im.height // 2), Image.LANCZOS).save(OUT / "immagini" / f"{nome}.jpg", quality=95)
    else:
        shutil.copy(src, OUT / "immagini" / f"{nome}.jpg")


coppie = []
vuote_ok = set()
if a.vuote_ok:
    vo = pd.read_csv(a.vuote_ok); vuote_ok = set(vo.loc[vo["ok"].astype(str).str.lower().isin(["s", "si", "true", "1"]), "immagine"])
FOTO_VUOTE = {"img_20260911_101919", "img_20260911_102247", "img_20260911_102508"}


def sorgenti(g):
    """immagini FLUX intere da usare per il gruppo g (modifiche 4-6)"""
    if g == "G1":
        return sorted((F / "G1" / "intere").glob("*.jpg"))
    if a.senza_g2b_g3:
        return []
    cart = Path(a.g2b_esposte) if g == "G2b" else Path(a.flux_v2) / "addestramento" / "G3" / "intere"
    out = []
    for p in sorted(cart.glob("*.jpg")):
        foto, var = p.stem.split("__")
        if foto in FOTO_VUOTE:   # per le vuote valgono solo le *_v2_vuota giudicate buone da Andrea
            if var.endswith("_v2_vuota") and p.stem in vuote_ok:
                out.append(p)
        elif var.endswith("_v2"):
            out.append(p)
    return out


for g in ("G1", "G2b", "G3"):
    for p in sorgenti(g):
        if p.stem not in acc:
            continue
        foto, variante = p.stem.split("__")
        variante = variante.replace("_v2_vuota", "").replace("_v2", "")
        pc = C / g / "intere" / f"{foto}__{variante}.jpg"
        if not pc.exists():
            raise SystemExit(f"manca la gemella classica di {p.name} ({pc.name})")
        nf, nc = f"{foto}__{g}_{variante}__flux", f"{foto}__{g}_{variante}__classico"
        copia(p, nf); copia(pc, nc); etichetta(nf, righe_vere(foto)); etichetta(nc, righe_vere(foto))
        coppie.append(dict(gruppo=g, foto=foto, variante=variante, flux=nf, classico=nc))
for foto in sorted(open(Q / "g2a_foto.txt").read().split()):
    p = Path(a.g2a) / f"{foto}_fluxbianco.jpg"
    if p.stem not in acc or not p.exists():
        continue
    pc = C / "G2a" / "intere" / f"{foto}__bianco_28-10.jpg"
    nf, nc = f"{foto}__G2a__flux", f"{foto}__G2a__classico"
    copia(p, nf); copia(pc, nc); etichetta(nf, righe_vere(foto)); etichetta(nc, righe_vere(foto))
    coppie.append(dict(gruppo="G2a", foto=foto, variante="bianco_28-10", flux=nf, classico=nc))
sf, sc = pd.read_csv(a.stati_g4_flux), pd.read_csv(a.stati_g4_classico)
for foto, g in sf.groupby("foto_originale"):
    if not g["modificata"].any():
        continue
    gc = sc[sc["foto_originale"] == foto].set_index("capsule_id")
    if (g.set_index("capsule_id")["stato"] != gc["stato"].reindex(g["capsule_id"])).any():
        raise SystemExit(f"{foto}: stati diversi tra FLUX e classico (escludi non applicato allo stesso modo?)")
    nf, nc = f"{foto}__G4__flux", f"{foto}__G4__classico"
    copia(F / "G4" / "composte" / f"{foto}__G4.jpg", nf, meta=True); copia(C / "G4" / "composte" / f"{foto}__G4.jpg", nc, meta=True)
    r = [(x.stato, x.bbox_x, x.bbox_y, x.bbox_w, x.bbox_h) for x in g.itertuples()]
    etichetta(nf, r); etichetta(nc, r)
    coppie.append(dict(gruppo="G4", foto=foto, variante="difetti", flux=nf, classico=nc))
P = pd.DataFrame(coppie); P.to_csv(OUT / "coppie.csv", index=False)
rng = random.Random(20261105)
moneta = [rng.random() < 0.5 for _ in range(len(P))]
bracci = {"R": [],
          "R+COPIE": [f"copia:{f}" for f in P["foto"]],
          "R+FLUX": list(P["flux"]),
          "R+CLASSICO": list(P["classico"]),
          "R+FLUX+CLASSICO": [fl if mo else cl for fl, cl, mo in zip(P["flux"], P["classico"], moneta)]}
(OUT / "bracci.json").write_text(json.dumps(bracci, indent=1))
print(P.groupby("gruppo").size().to_string()); print("N =", len(P), "coppie;", sum(moneta), "FLUX e", len(P) - sum(moneta), "classiche nel braccio misto")
