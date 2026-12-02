# -*- coding: utf-8 -*-
"""Prova esplorativa DefectFill (modifica 9): fogli del controllo alla cieca di Andrea, identico a quello di G4 FLUX.
Tutte le capsule modificate da DefectFill (dalle foto composte con componi.py) + 60 esche vere mai viste prima
(30 buone, 26 rotte, 4 vuote, come in G4), da foto di addestramento diverse dalle 74 di G4, escluse le esche gia'
usate nei controlli di G4 e del G4 classico. Ritaglio e lettere identici: b, r, v, d, x.
Uso: python prepara_controlli_df.py --uscite <uscite DF composte> --foto-dir <foto> --master capsule_master.csv
     --split split.csv --esche-viste <chiave G4> <chiave G4 classico> --out <cartella>"""
import argparse, random
from pathlib import Path
import pandas as pd
from PIL import Image, ImageDraw, ImageOps

ap = argparse.ArgumentParser()
for k in ("--uscite", "--foto-dir", "--master", "--split", "--out"):
    ap.add_argument(k, required=True)
ap.add_argument("--esche-viste", nargs="+", required=True)
a = ap.parse_args()
SEED = 20261110
C, O = Path(a.uscite) / "addestramento" / "G4", Path(a.out) / "G4_defectfill"
foto_path = {p.stem: p for p in Path(a.foto_dir).rglob("*.jpg")}


def ritaglio(img, b, lato_px=600):   # identico a prepara_controlli.py
    W, H = img.size
    cx, cy, w, h = b.bbox_x * W, b.bbox_y * H, b.bbox_w * W, b.bbox_h * H
    L = 2.2 * max(w, h); x0, y0 = cx - L / 2, cy - L / 2
    c = Image.new("RGB", (int(L), int(L)), (128, 128, 128))
    c.paste(img.crop((int(max(0, x0)), int(max(0, y0)), int(min(W, x0 + L)), int(min(H, y0 + L)))), (int(max(0, -x0)), int(max(0, -y0))))
    d = ImageDraw.Draw(c); bx, by = cx - w / 2 - x0, cy - h / 2 - y0
    d.rectangle([bx - 4, by - 4, bx + w + 4, by + h + 4], outline=(0, 200, 255), width=max(2, int(L / 150)))
    return c.resize((lato_px, lato_px), Image.LANCZOS)


m = pd.read_csv(a.master); m["stato"] = m["defect_type"].fillna("buona"); mi = m.set_index("capsule_id")
st = pd.read_csv(C / "G4_stati.csv"); mod = st[st["modificata"]]
el = [(C / "composte" / f"{r.foto_originale}__G4.jpg", mi.loc[r.capsule_id], dict(tipo="defectfill", capsule_id=r.capsule_id, richiesta=r.stato))
      for r in mod.itertuples()]
tr = set(pd.read_csv(a.split).query("insieme == 'addestramento'")["foto"])
viste = set().union(*[set(pd.read_csv(f)["capsule_id"]) for f in a.esche_viste])
pool = m[m["image_id"].isin(tr) & ~m["image_id"].isin(set(st["foto_originale"])) & ~m["capsule_id"].isin(viste)]
rng = random.Random(SEED)
for stato, n in (("buona", 30), ("rotta_tagliata", 26), ("vuota", 4)):
    for r in pool[pool["stato"] == stato].sample(n=n, random_state=rng.randrange(10 ** 6)).itertuples():
        el.append((foto_path[r.image_id], mi.loc[r.capsule_id], dict(tipo="esca", capsule_id=r.capsule_id, richiesta=r.stato)))
(O / "ritagli").mkdir(parents=True, exist_ok=True); (O / "chiave_non_aprire").mkdir(exist_ok=True)
random.Random(SEED).shuffle(el); chiave = []
for i, (p, b, info) in enumerate(el, 1):
    cod = f"DF{i:03d}"
    ritaglio(ImageOps.exif_transpose(Image.open(p)).convert("RGB"), b).save(O / "ritagli" / f"{cod}.jpg", quality=90)
    chiave.append(dict(codice=cod, **info))
pd.DataFrame(chiave).to_csv(O / "chiave_non_aprire" / "chiave.csv", index=False)
pd.DataFrame(dict(codice=[c["codice"] for c in chiave], stato="", nota="")).to_csv(O / "foglio.csv", sep=";", index=False, encoding="utf-8-sig")
print(len(chiave), "ritagli:", pd.DataFrame(chiave).groupby(["tipo", "richiesta"]).size().to_dict())
