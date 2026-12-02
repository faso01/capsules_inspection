# -*- coding: utf-8 -*-
"""Generazioni FLUX.1 Kontext del test fisso (5/11/2026). Esegue le righe di piano.csv di un job.
- tipo "intera": tutta la foto (raddrizzata) va a FLUX alla risoluzione di Kontext piu' vicina alle sue proporzioni
  (come il 28/10: 880x1184 per le verticali); uscita in <out>/<uso>/<gruppo>/intere/<foto>__<variante>.jpg
- tipo "locale": un ritaglio quadrato attorno alla capsula (lato 2,2 x il lato maggiore del riquadro), portato a
  1024x1024, modificato da FLUX e riportato alla misura del ritaglio; si salva solo il ritaglio modificato
  (<out>/<uso>/<gruppo>/ritagli/<lavoro>.jpg) con la sua posizione in ritagli.csv. La foto finale si compone dopo,
  su CPU, con componi.py: cosi' una modifica scartata al controllo si toglie senza rifare FLUX.
Riavviabile: i lavori gia' fatti si saltano. Parametri e tempi in <out>/log_job<N>.json.
Uso nel job:    python3 genera.py --job 1 --foto-dir /scratch.hpc/$USER/diff_exp/corsa_v2/dati/foto --out /scratch.hpc/$USER/flux_tf/uscite
Collaudo senza modello (pochi secondi):  python3 genera.py --job 1 --foto-dir ... --out ... --finto --solo 3"""
import argparse, csv, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageFilter, ImageDraw
from prompts import PROMPT, LATO_RITAGLIO

ap = argparse.ArgumentParser()
ap.add_argument("--job", type=int, required=True)
ap.add_argument("--piano", default=str(Path(__file__).with_name("piano.csv")))
ap.add_argument("--capsule", default=str(Path(__file__).with_name("capsule_box.csv")))
ap.add_argument("--foto-dir", required=True); ap.add_argument("--out", required=True)
ap.add_argument("--passi", type=int, default=28); ap.add_argument("--guida", type=float, default=2.5)
ap.add_argument("--solo", type=int, default=0); ap.add_argument("--finto", action="store_true")
a = ap.parse_args()

SOTTO = {"bianco_20261013": "bianco_20261013", "bianco_20261014": "bianco_20261014", "bianco_20261015": "bianco_20261015"}
def percorso_foto(foto, sess):
    return Path(a.foto_dir) / SOTTO.get(sess, "verde") / f"{foto}.jpg"

def apri(p):
    return ImageOps.exif_transpose(Image.open(p)).convert("RGB")

RISOLUZIONI = [(672, 1568), (688, 1504), (720, 1456), (752, 1392), (800, 1328), (832, 1248), (880, 1184), (944, 1104),
               (1024, 1024), (1104, 944), (1184, 880), (1248, 832), (1328, 800), (1392, 752), (1456, 720), (1504, 688), (1568, 672)]
def misura_kontext(img):
    ar = img.width / img.height
    return min(RISOLUZIONI, key=lambda wh: abs(ar - wh[0] / wh[1]))

piano = pd.read_csv(a.piano, dtype=str).fillna("")
piano = piano[piano["job"] == str(a.job)]
if a.solo:
    piano = piano.head(a.solo)
box = pd.read_csv(a.capsule).set_index("capsule_id")
out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
print(f"job {a.job}: {len(piano)} lavori ({'collaudo finto' if a.finto else 'FLUX.1 Kontext'})", flush=True)

if a.finto:
    def modifica(img, prompt, w, h):
        r = img.resize((w, h))
        if "background" in prompt and "white" in prompt.split("background")[1][:40]:
            return Image.blend(r, Image.new("RGB", r.size, (235, 235, 235)), 0.5)
        return r.filter(ImageFilter.GaussianBlur(4)).point(lambda v: min(255, int(v * 1.25)))
else:
    import torch
    from diffusers import FluxKontextPipeline
    mem = torch.cuda.get_device_properties(0).total_memory / 2 ** 30
    print(f"GPU {torch.cuda.get_device_name(0)}, {mem:.0f} GiB", flush=True)
    t0 = time.time()
    pipe = FluxKontextPipeline.from_pretrained("black-forest-labs/FLUX.1-Kontext-dev", torch_dtype=torch.bfloat16)
    if mem >= 40:
        pipe.to("cuda")
    else:
        print("meno di 40 GiB: uso enable_model_cpu_offload", flush=True); pipe.enable_model_cpu_offload()
    print(f"FLUX caricato in {(time.time() - t0) / 60:.1f} min", flush=True)
    try:
        from diffusers.pipelines.flux.pipeline_flux_kontext import PREFERRED_KONTEXT_RESOLUTIONS as R
        RISOLUZIONI = [tuple(x) for x in R]
    except ImportError:
        pass

    def modifica(img, prompt, w, h, seed=0):
        o = pipe(image=img, prompt=prompt, width=w, height=h, guidance_scale=a.guida, num_inference_steps=a.passi,
                 generator=torch.Generator(device="cpu").manual_seed(seed)).images[0]
        if o.size != (w, h):
            raise SystemExit(f"FLUX ha dato {o.size} invece di {(w, h)}: mi fermo")
        return o

logf = out / f"log_job{a.job}.json"
log = json.loads(logf.read_text()) if logf.exists() else {}
log.setdefault("parametri", dict(modello=None if a.finto else "black-forest-labs/FLUX.1-Kontext-dev",
                                 passi=a.passi, guida=a.guida, lato_ritaglio=LATO_RITAGLIO, prompt=PROMPT))
log.setdefault("lavori", {})
cache = (None, None)
fatti = 0
for k, r in enumerate(piano.itertuples(index=False), start=1):
    cart = out / r.uso / r.gruppo
    if r.tipo == "intera":
        dst = cart / "intere" / f"{r.foto}__{r.variante}.jpg"
    else:
        dst = cart / "ritagli" / f"{r.lavoro}.jpg"
    if dst.exists():
        continue
    dst.parent.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    if cache[0] != r.foto:
        cache = (r.foto, apri(percorso_foto(r.foto, r.sessione)))
    img = cache[1]
    W, H = img.size
    if r.tipo == "intera":
        w, h = misura_kontext(img)
        mod = modifica(img, PROMPT[r.richiesta], w, h)
        mod.save(dst, quality=95)
        info = dict(misura=[w, h])
        if k <= 4:   # anteprima affiancata con i riquadri veri sopra
            prev = cart / "anteprime"; prev.mkdir(exist_ok=True)
            aff = Image.new("RGB", (w * 2 + 10, h), (255, 255, 255)); aff.paste(img.resize((w, h)), (0, 0)); aff.paste(mod, (w + 10, 0))
            d = ImageDraw.Draw(aff)
            for _, b in box[box["foto"] == r.foto].iterrows():
                for ox in (0, w + 10):
                    d.rectangle([ox + (b.bbox_x - b.bbox_w / 2) * w, (b.bbox_y - b.bbox_h / 2) * h,
                                 ox + (b.bbox_x + b.bbox_w / 2) * w, (b.bbox_y + b.bbox_h / 2) * h], outline=(255, 0, 255), width=2)
            aff.save(prev / dst.name, quality=85)
    else:
        b = box.loc[r.capsule_id]
        cx, cy, bw, bh = b.bbox_x * W, b.bbox_y * H, b.bbox_w * W, b.bbox_h * H
        lato = int(round(LATO_RITAGLIO[r.richiesta] * max(bw, bh)))
        # la capsula resta sempre al centro del ritaglio (il prompt parla della capsula "al centro"): vicino al bordo
        # della foto il ritaglio esce dalla foto e la parte mancante si riempie con il colore mediano del ritaglio (la superficie)
        x0 = int(round(cx - lato / 2)); y0 = int(round(cy - lato / 2))
        A = np.asarray(img)
        ax0, ay0, ax1, ay1 = max(0, x0), max(0, y0), min(W, x0 + lato), min(H, y0 + lato)
        dentro = A[ay0:ay1, ax0:ax1]
        tela = np.empty((lato, lato, 3), dtype=np.uint8); tela[:] = np.median(dentro.reshape(-1, 3), axis=0).astype(np.uint8)
        tela[ay0 - y0:ay1 - y0, ax0 - x0:ax1 - x0] = dentro
        crop = Image.fromarray(tela)
        mod = modifica(crop.resize((1024, 1024), Image.LANCZOS), PROMPT[r.richiesta], 1024, 1024)
        mod.resize((lato, lato), Image.LANCZOS).save(dst, quality=95)
        info = dict(x0=x0, y0=y0, lato=lato)
        tab = cart / "ritagli.csv"
        nuovo = not tab.exists()
        with open(tab, "a", newline="") as f:
            wr = csv.writer(f)
            if nuovo:
                wr.writerow(["lavoro", "foto", "capsule_id", "richiesta", "x0", "y0", "lato"])
            wr.writerow([r.lavoro, r.foto, r.capsule_id, r.richiesta, x0, y0, lato])
    info["secondi"] = round(time.time() - t0, 1)
    log["lavori"][r.lavoro] = info
    logf.write_text(json.dumps(log, indent=1), encoding="utf-8")
    fatti += 1
    print(f"{k}/{len(piano)} {r.lavoro} {r.gruppo} {r.foto} {r.variante} {r.capsule_id} in {info['secondi']:.0f} s", flush=True)
print(f"job {a.job} finito: {fatti} lavori nuovi, {len(log['lavori'])} in tutto")
