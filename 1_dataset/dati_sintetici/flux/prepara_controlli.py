# -*- coding: utf-8 -*-
"""Fogli per i controlli alla cieca di Andrea sulle immagini FLUX (protocollo, modifica 1). Si lancia sul PC dopo
componi.py e dopo il filtro. Ogni controllo ha: ritagli\\<codice>.jpg (capsula nel riquadro azzurro, nessuna
etichetta), foglio.csv da compilare (b / r / v / d) e chiave_non_aprire\\chiave.csv.
  G4        tutte le capsule modificate da FLUX (foto composte), mescolate con 60 capsule vere di addestramento
            (30 buone, 30 difettose) che fanno da esca
  G1-G3     100 capsule a caso dalle immagini intere accettate dal filtro
  R1, R3    50 capsule a caso ciascuna
Uso: python prepara_controlli.py --uscite <uscite FLUX> --foto-dir <foto originali> --out <cartella controlli>
     [--accettate accettate.csv]   (colonne: immagine; senza, si usano tutte le immagini intere)"""
import argparse, random
from pathlib import Path
import pandas as pd
from PIL import Image, ImageOps, ImageDraw

ap = argparse.ArgumentParser()
ap.add_argument("--uscite", required=True); ap.add_argument("--foto-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--accettate", default="")
ap.add_argument("--g2a-dir", default="", help="cartella delle foto FLUX del 28/10 (diffusione\\foto_flux), per G2a")
a = ap.parse_args()
Q = Path(__file__).resolve().parent
piano = pd.read_csv(Q / "piano.csv", dtype=str).fillna("")
box = pd.read_csv(Q / "capsule_box.csv")
split = pd.read_csv(Q / "split.csv")
U, O = Path(a.uscite), Path(a.out)
SEED = 20261106
acc = set(pd.read_csv(a.accettate)["immagine"]) if a.accettate else None
SOTTO = {"bianco_20261013": "bianco_20261013", "bianco_20261014": "bianco_20261014", "bianco_20261015": "bianco_20261015"}


def ritaglio(img, b, lato_px=600):
    W, H = img.size
    cx, cy, w, h = b.bbox_x * W, b.bbox_y * H, b.bbox_w * W, b.bbox_h * H
    L = 2.2 * max(w, h); x0, y0 = cx - L / 2, cy - L / 2
    c = Image.new("RGB", (int(L), int(L)), (128, 128, 128))
    c.paste(img.crop((int(max(0, x0)), int(max(0, y0)), int(min(W, x0 + L)), int(min(H, y0 + L)))), (int(max(0, -x0)), int(max(0, -y0))))
    d = ImageDraw.Draw(c); bx, by = cx - w / 2 - x0, cy - h / 2 - y0
    d.rectangle([bx - 4, by - 4, bx + w + 4, by + h + 4], outline=(0, 200, 255), width=max(2, int(L / 150)))
    return c.resize((lato_px, lato_px), Image.LANCZOS)


def scrivi(nome, elementi):
    """elementi: lista di (immagine PIL gia' aperta o percorso, riga box, info dict)"""
    d = O / nome; (d / "ritagli").mkdir(parents=True, exist_ok=True); (d / "chiave_non_aprire").mkdir(exist_ok=True)
    rng = random.Random(SEED); rng.shuffle(elementi)
    chiave, cache = [], {}
    for i, (p, b, info) in enumerate(elementi, 1):
        if p not in cache:
            cache = {p: ImageOps.exif_transpose(Image.open(p)).convert("RGB")}
        cod = f"{nome[:2].upper()}{i:03d}"
        ritaglio(cache[p], b).save(d / "ritagli" / f"{cod}.jpg", quality=90)
        chiave.append(dict(codice=cod, **info))
    pd.DataFrame(chiave).to_csv(d / "chiave_non_aprire" / "chiave.csv", index=False)
    pd.DataFrame(dict(codice=[c["codice"] for c in chiave], stato="", nota="")).to_csv(d / "foglio.csv", sep=";", index=False, encoding="utf-8-sig")
    print(nome, len(chiave), "ritagli")


bx = box.set_index("capsule_id")
# G4: capsule modificate + esche
el = []
g4 = piano[piano["gruppo"] == "G4"]
for r in g4.itertuples(index=False):
    p = U / "addestramento" / "G4" / "composte" / f"{r.foto}__G4.jpg"
    if (U / "addestramento" / "G4" / "ritagli" / f"{r.lavoro}.jpg").exists() and p.exists():
        el.append((p, bx.loc[r.capsule_id], dict(tipo="flux", lavoro=r.lavoro, capsule_id=r.capsule_id, richiesta=r.richiesta)))
tr = split[split["insieme"] == "addestramento"]
m = pd.read_csv(Q.parent.parent / "master" / "capsule_master.csv") if (Q.parent.parent / "master" / "capsule_master.csv").exists() else None
if m is not None:
    m["stato"] = m["defect_type"].fillna("buona"); m = m[m["image_id"].isin(tr["foto"])]
    rng = random.Random(SEED)
    for stato, n in (("buona", 30), ("difettosa", 30)):
        pool = m[m["stato"] == "buona"] if stato == "buona" else m[m["stato"] != "buona"]
        for r in pool.sample(n=n, random_state=rng.randrange(10 ** 6)).itertuples():
            p = Path(a.foto_dir) / SOTTO.get(r.batch, "verde") / f"{r.image_id}.jpg"
            el.append((p, r, dict(tipo="esca", lavoro="", capsule_id=r.capsule_id, richiesta=r.stato)))
scrivi("G4_difetti", el)

# campioni dalle immagini intere
def campione(gruppi, nome, n):
    righe = []
    for g in gruppi:
        uso = "robustezza" if g.startswith("R") else "addestramento"
        cart = Path(a.g2a_dir) if g == "G2a" else U / uso / g / "intere"
        for p in sorted(cart.glob("*.jpg")) if str(cart) else []:
            if g == "G2a" and p.stem.replace("_fluxbianco", "") not in set(open(Q / "g2a_foto.txt").read().split()):
                continue
            if acc is not None and p.stem not in acc:
                continue
            foto = p.stem.split("__")[0].replace("_fluxbianco", "")
            for b in box[box["foto"] == foto].itertuples():
                righe.append((p, b, dict(tipo=g, immagine=p.stem, capsule_id=b.capsule_id, richiesta=b.stato)))
    rng = random.Random(SEED + len(nome))
    scrivi(nome, rng.sample(righe, min(n, len(righe))))

campione(["G1", "G2b", "G3"] + (["G2a"] if a.g2a_dir else []), "G1-G3_campione", 100)
campione(["R1"], "R1_campione", 50)
campione(["R3"], "R3_campione", 50)
