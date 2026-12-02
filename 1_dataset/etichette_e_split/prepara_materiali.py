# Prepara i materiali per Andrea (protocollo, sezioni 8 e 9):
#  1) ricontrollo alla cieca delle etichette del test interno: 160 capsule a caso + i 5 casi noti di P11, ritagli senza etichetta;
#  2) figure guida per disegnare la bolla delle 84 gialle buone del 3/8 (senza peso).
# Uso, dalla cartella test_fisso\script:  python prepara_materiali.py
import os, csv, random
import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont

QUI = os.path.dirname(os.path.abspath(__file__))
TF = os.path.dirname(QUI)
T = os.path.dirname(os.path.dirname(TF))
SEED = 20261104
N = 160
NOTI = ["20261013_142004_c04", "20261013_142004_c07", "20261015_153951_c02", "20261015_160215_c03", "20261015_155703_c07"]

split = pd.read_csv(os.path.join(TF, "split.csv"))
percorso = dict(zip(split["foto"], split["percorso"]))
test = set(split.loc[split["insieme"] == "test_interno", "sessione"])
m = pd.read_csv(os.path.join(TF, "master", "capsule_master.csv"))
m["stato"] = m["defect_type"].fillna("buona")
mt = m[m["batch"].isin(test)].copy()
assert len(mt) == 819, len(mt)
for c in NOTI:
    assert c in set(mt["capsule_id"]), c

def apri(img_id):
    return ImageOps.exif_transpose(Image.open(os.path.join(T, percorso[img_id]))).convert("RGB")

def font(sz):
    for f in ("arialbd.ttf", "DejaVuSans-Bold.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"):
        try:
            return ImageFont.truetype(f, sz)
        except OSError:
            pass
    return ImageFont.load_default()

# ---------- 1) campione per il ricontrollo ----------
pool = mt[~mt["capsule_id"].isin(NOTI)]
gruppi = pool.groupby(["batch", "stato"])
quote = {k: len(g) * N / len(pool) for k, g in gruppi}
n = {k: max(5, int(q)) for k, q in quote.items()}
resto = sorted(quote, key=lambda k: quote[k] - int(quote[k]), reverse=True)
i = 0
while sum(n.values()) < N:
    n[resto[i % len(resto)]] += 1
    i += 1
rng = random.Random(SEED)
scelte = []
for k, g in sorted(gruppi, key=lambda x: x[0]):
    ids = sorted(g["capsule_id"])
    scelte += [(c, "casuale") for c in rng.sample(ids, n[k])]
scelte += [(c, "caso_noto_P11") for c in NOTI]
rng.shuffle(scelte)

RC = os.path.join(TF, "ricontrollo_etichette")
os.makedirs(os.path.join(RC, "ritagli"), exist_ok=True)
os.makedirs(os.path.join(RC, "chiave_non_aprire"), exist_ok=True)
info = mt.set_index("capsule_id")
cache = {}
chiave, foglio = [], []
for j, (cid, tipo) in enumerate(scelte, start=1):
    r = info.loc[cid]
    if r["image_id"] not in cache:
        cache = {r["image_id"]: apri(r["image_id"])}
    im = cache[r["image_id"]]
    W, H = im.size
    cx, cy, w, h = r["bbox_x"] * W, r["bbox_y"] * H, r["bbox_w"] * W, r["bbox_h"] * H
    lato = 2.2 * max(w, h)
    x0, y0 = int(cx - lato / 2), int(cy - lato / 2)
    crop = Image.new("RGB", (int(lato), int(lato)), (128, 128, 128))
    crop.paste(im.crop((max(0, x0), max(0, y0), min(W, x0 + int(lato)), min(H, y0 + int(lato)))), (max(0, -x0), max(0, -y0)))
    d = ImageDraw.Draw(crop)
    bx0, by0 = cx - w / 2 - x0, cy - h / 2 - y0
    d.rectangle([bx0 - 6, by0 - 6, bx0 + w + 6, by0 + h + 6], outline=(0, 200, 255), width=max(3, int(lato / 150)))
    crop = crop.resize((600, 600), Image.LANCZOS)
    codice = f"R{j:03d}"
    crop.save(os.path.join(RC, "ritagli", codice + ".jpg"), quality=92)
    chiave.append(dict(codice=codice, capsule_id=cid, sessione=r["batch"], foto=r["image_id"], etichetta=r["stato"], tipo=tipo))
    foglio.append(dict(codice=codice, stato="", nota=""))
pd.DataFrame(chiave).to_csv(os.path.join(RC, "chiave_non_aprire", "chiave.csv"), index=False)
with open(os.path.join(RC, "foglio_ricontrollo.csv"), "w", newline="", encoding="utf-8-sig") as f:
    wr = csv.DictWriter(f, fieldnames=["codice", "stato", "nota"], delimiter=";")
    wr.writeheader(); wr.writerows(foglio)
print("ricontrollo:", len(scelte), "ritagli;", pd.DataFrame(chiave).groupby(["sessione", "etichetta"]).size().to_dict())

# ---------- 2) guida per le bolle del 3/8 ----------
BG = os.path.join(TF, "bolle_3-8", "guida")
os.makedirs(BG, exist_ok=True)
b38 = m[(m["batch"] == "20260803_giallo") & (m["stato"] == "buona")].copy()
assert len(b38) == 84, len(b38)
elenco = []
k = 0
for img_id, g in b38.groupby("image_id"):
    im = apri(img_id)
    W, H = im.size
    d = ImageDraw.Draw(im)
    fnt = font(int(W / 30))
    g = g.assign(rr=(g["bbox_y"] * 8).round(), cc=g["bbox_x"]).sort_values(["rr", "cc"])
    for _, r in g.iterrows():
        k += 1
        cx, cy, w, h = r["bbox_x"] * W, r["bbox_y"] * H, r["bbox_w"] * W, r["bbox_h"] * H
        d.rectangle([cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2], outline=(0, 200, 255), width=max(4, W // 400))
        d.text((cx - w / 2 + 8, cy - h / 2 + 4), str(k), fill=(255, 255, 255), font=fnt, stroke_width=4, stroke_fill=(0, 0, 0))
        elenco.append(dict(numero=k, foto=img_id, capsule_id=r["capsule_id"]))
    im.thumbnail((1600, 1600))
    im.save(os.path.join(BG, img_id + "_guida.jpg"), quality=90)
pd.DataFrame(elenco).to_csv(os.path.join(TF, "bolle_3-8", "elenco_buone_3-8.csv"), index=False)
print("bolle 3/8:", len(elenco), "gialle buone in", b38["image_id"].nunique(), "foto")
