# -*- coding: utf-8 -*-
"""Prova esplorativa DefectFill (modifica 9): genera i difetti sulle 258 capsule buone di G4 (bersagli/ di prepara_df.py)
con il modello del tipo giusto (bersagli.csv, colonna tipo; le gialle vuote usano verde_vuota).
Come nell'articolo: DDIM 50 passi, 8 candidati per capsula, si tiene quello con LPIPS (AlexNet) piu' ALTO dentro la
maschera rispetto alla capsula buona originale ("low-fidelity selection": scarta i tentativi che ridisegnano la buona).
Guida 7,5 (non detta dall'articolo), semi 0-7 per capsula.
Scrive nella struttura che componi.py si aspetta per G4: <out>/addestramento/G4/ritagli/<lavoro>.jpg (alla risoluzione
del ritaglio originale, lato in px) e ritagli.csv; in piu' scelta.csv (LPIPS di tutti i candidati) e, per le prime 6
capsule di ogni tipo, i candidati affiancati in anteprime/.
Uso: python genera_df.py --modello <sd2-inpainting> --dati dati_df --modelli modelli_df --out uscite_df [--tipo blu_rotta] [--quanti N]"""
import argparse, csv, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch
from PIL import Image

ap = argparse.ArgumentParser()
ap.add_argument("--modello", required=True); ap.add_argument("--dati", required=True); ap.add_argument("--modelli", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--tipo", default=""); ap.add_argument("--quanti", type=int, default=0)
ap.add_argument("--candidati", type=int, default=8); ap.add_argument("--passi", type=int, default=50); ap.add_argument("--guida", type=float, default=7.5)
a = ap.parse_args()

from diffusers import DDIMScheduler, StableDiffusionInpaintPipeline
from peft import LoraConfig, set_peft_model_state_dict
import lpips

dev = "cuda" if torch.cuda.is_available() else "cpu"   # cpu solo per il collaudo di Claude
D = Path(a.dati); B = pd.read_csv(D / "bersagli.csv")
if a.tipo:
    B = B[B["tipo"] == a.tipo]
OUT = Path(a.out) / "addestramento" / "G4"; (OUT / "ritagli").mkdir(parents=True, exist_ok=True); (OUT / "anteprime").mkdir(exist_ok=True)
metrica = lpips.LPIPS(net="alex").to(dev).eval()


def lpips_maschera(orig, cand, msk):
    """LPIPS nel rettangolo che contiene la maschera; fuori dalla maschera il candidato prende i pixel originali."""
    ys, xs = np.nonzero(msk); y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    o = orig[y0:y1, x0:x1].astype(np.float32); c = cand[y0:y1, x0:x1].astype(np.float32); m = msk[y0:y1, x0:x1, None]
    c = c * m + o * (1 - m)
    t = lambda z: torch.from_numpy(np.asarray(Image.fromarray(z.astype(np.uint8)).resize((256, 256), Image.BICUBIC))).permute(2, 0, 1)[None].float().div(127.5).sub(1).to(dev)
    with torch.no_grad():
        return float(metrica(t(o), t(c)))


tab = OUT / "ritagli.csv"; scelte = OUT / "scelta.csv"
for f, cols in ((tab, ["lavoro", "foto", "capsule_id", "richiesta", "x0", "y0", "lato"]),
                (scelte, ["lavoro", "tipo", "scelto"] + [f"lpips_{k}" for k in range(a.candidati)] + ["secondi"])):
    if not f.exists():
        with open(f, "w", newline="") as fh:
            csv.writer(fh).writerow(cols)
fatti = set(pd.read_csv(tab)["lavoro"]) if tab.exists() else set()

for tipo, g in B.groupby("tipo"):
    pesi = torch.load(Path(a.modelli) / f"{tipo}.pt", map_location="cpu")
    cfg = pesi["config"]
    pipe = StableDiffusionInpaintPipeline.from_pretrained(a.modello, torch_dtype=torch.float16 if dev == "cuda" else torch.float32, safety_checker=None, requires_safety_checker=False)
    pipe.scheduler = DDIMScheduler.from_config(pipe.scheduler.config)
    lo = cfg["lora"]
    pipe.unet.add_adapter(LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=0.0, target_modules=["to_q", "to_k", "to_v", "to_out.0"]))
    pipe.text_encoder.add_adapter(LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=0.0, target_modules=["q_proj", "k_proj", "v_proj", "out_proj"]))
    ru = set_peft_model_state_dict(pipe.unet, pesi["unet"]); rt = set_peft_model_state_dict(pipe.text_encoder, pesi["testo"])
    for nome, r in (("unet", ru), ("testo", rt)):
        mancanti = [k for k in getattr(r, "unexpected_keys", []) if "lora" in k]
        assert not mancanti, f"{tipo}: pesi LoRA non caricati nella {nome}: {mancanti[:3]}"
    if dev == "cuda":
        pipe.unet.half(); pipe.text_encoder.half()
    pipe = pipe.to(dev); pipe.set_progress_bar_config(disable=True)
    righe = g if not a.quanti else g.head(a.quanti)
    print(f"{tipo}: {len(righe)} capsule, modello addestrato su {cfg['riferimenti']} riferimenti, {cfg['passi']} passi", flush=True)
    for k, r in enumerate(righe.itertuples()):
        if r.lavoro in fatti:
            continue
        t0 = time.time()
        img = Image.open(D / "bersagli" / f"{r.lavoro}.jpg").convert("RGB")
        mk = Image.open(D / "bersagli" / f"{r.lavoro}_mask.png").convert("L")
        cand = []
        for s0 in range(0, a.candidati, 4):   # 4 candidati alla volta (11 GB sulla 2080 Ti)
            n = min(4, a.candidati - s0)
            gen = [torch.Generator(dev).manual_seed(s) for s in range(s0, s0 + n)]
            cand += pipe(prompt=cfg["prompt_oggetto"], image=img, mask_image=mk, num_inference_steps=a.passi, num_images_per_prompt=n,
                         guidance_scale=a.guida, generator=gen, height=img.height, width=img.width, strength=1.0).images
        o = np.asarray(img); m = (np.asarray(mk) > 127).astype(np.float32)
        punti = [lpips_maschera(o, np.asarray(c), m) for c in cand]
        best = int(np.argmax(punti))
        cand[best].resize((int(r.lato), int(r.lato)), Image.LANCZOS).save(OUT / "ritagli" / f"{r.lavoro}.jpg", quality=95)
        if k < 6:
            aff = Image.new("RGB", (img.width * (a.candidati + 1), img.height), "white"); aff.paste(img, (0, 0))
            for j, c in enumerate(cand):
                aff.paste(c, ((j + 1) * img.width, 0))
            aff.resize((aff.width // 4, aff.height // 4)).save(OUT / "anteprime" / f"{r.lavoro}_{tipo}_scelto{best}.jpg", quality=85)
        with open(tab, "a", newline="") as fh:
            csv.writer(fh).writerow([r.lavoro, r.foto, r.capsule_id, r.richiesta, r.x0, r.y0, r.lato])
        with open(scelte, "a", newline="") as fh:
            csv.writer(fh).writerow([r.lavoro, tipo, best] + [round(p, 4) for p in punti] + [round(time.time() - t0, 1)])
        print(f"  {r.lavoro} {r.capsule_id}: scelto {best}, LPIPS {punti[best]:.3f} (min {min(punti):.3f}), {time.time() - t0:.0f} s", flush=True)
    del pipe; torch.cuda.empty_cache()
print("finito", flush=True)
