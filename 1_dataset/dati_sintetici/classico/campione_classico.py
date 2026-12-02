# -*- coding: utf-8 -*-
"""Modifica 7: campione alla cieca delle gemelle classiche di G4 (difetti veri incollati), SOLO per riportarne la
credibilita' accanto a quella di FLUX (non filtra nulla: il braccio esplorativo usa tutte le 258 modifiche).
50 capsule modificate (estratte con seed 20261109) + 25 esche vere (10 buone, 15 difettose) da foto di addestramento,
escluse le 60 esche gia' viste da Andrea in G4 e le foto modificate. I donatori NON si possono escludere: coprono
quasi tutte le difettose vere di addestramento (una capsula donatrice puo' quindi comparire due volte, nella sua foto vera
e incollata altrove: lo si dichiara). Stesso ritaglio e stesse lettere di G4.
Uso: python campione_classico.py --classico <uscite classiche> --foto-dir <foto> --master capsule_master.csv
     --split split.csv --esche-g4 <chiave.csv di G4> --out <cartella>"""
import argparse, random
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

ap = argparse.ArgumentParser()
for k in ("--classico", "--foto-dir", "--master", "--split", "--esche-g4", "--out"):
    ap.add_argument(k, required=True)
a = ap.parse_args()
SEED = 20261109
C, O = Path(a.classico) / "addestramento" / "G4", Path(a.out) / "G4_classico_campione"
SOTTO = {"bianco_20261013": "bianco_20261013", "bianco_20261014": "bianco_20261014", "bianco_20261015": "bianco_20261015"}


def ritaglio(img, b, lato_px=600):   # identico a prepara_controlli.py
    W, H = img.size
    cx, cy, w, h = b.bbox_x * W, b.bbox_y * H, b.bbox_w * W, b.bbox_h * H
    L = 2.2 * max(w, h); x0, y0 = cx - L / 2, cy - L / 2
    c = Image.new("RGB", (int(L), int(L)), (128, 128, 128))
    c.paste(img.crop((int(max(0, x0)), int(max(0, y0)), int(min(W, x0 + L)), int(min(H, y0 + L)))), (int(max(0, -x0)), int(max(0, -y0))))
    d = ImageDraw.Draw(c); bx, by = cx - w / 2 - x0, cy - h / 2 - y0
    d.rectangle([bx - 4, by - 4, bx + w + 4, by + h + 4], outline=(0, 200, 255), width=max(2, int(L / 150)))
    return c.resize((lato_px, lato_px), Image.LANCZOS)


st = pd.read_csv(C / "G4_stati.csv"); mod = st[st["modificata"]]
el = [(C / "composte" / f"{r.foto}.jpg", r, dict(tipo="classico", capsule_id=r.capsule_id, richiesta=r.stato))
      for r in mod.sample(n=50, random_state=SEED).itertuples()]
m = pd.read_csv(a.master); m["stato"] = m["defect_type"].fillna("buona")
tr = set(pd.read_csv(a.split).query("insieme == 'addestramento'")["foto"])
gia = set(pd.read_csv(a.esche_g4)["capsule_id"])
m = m[m["image_id"].isin(tr) & ~m["capsule_id"].isin(gia) & ~m["image_id"].isin(set(mod["foto_originale"]))]
rng = random.Random(SEED)
for buone, n in ((True, 10), (False, 15)):
    pool = m[(m["stato"] == "buona") == buone]
    for r in pool.sample(n=n, random_state=rng.randrange(10 ** 6)).itertuples():
        el.append((Path(a.foto_dir) / SOTTO.get(r.batch, "verde") / f"{r.image_id}.jpg", r, dict(tipo="esca", capsule_id=r.capsule_id, richiesta=r.stato)))
(O / "ritagli").mkdir(parents=True, exist_ok=True); (O / "chiave_non_aprire").mkdir(exist_ok=True)
random.Random(SEED).shuffle(el); chiave = []
for i, (p, b, info) in enumerate(el, 1):
    cod = f"GC{i:03d}"
    ritaglio(ImageOps.exif_transpose(Image.open(p)).convert("RGB"), b).save(O / "ritagli" / f"{cod}.jpg", quality=90)
    chiave.append(dict(codice=cod, **info))
pd.DataFrame(chiave).to_csv(O / "chiave_non_aprire" / "chiave.csv", index=False)
pd.DataFrame(dict(codice=[c["codice"] for c in chiave], stato="", nota="")).to_csv(O / "foglio.csv", sep=";", index=False, encoding="utf-8-sig")
print(len(chiave), "ritagli:", pd.DataFrame(chiave).groupby(["tipo", "richiesta"]).size().to_dict())
