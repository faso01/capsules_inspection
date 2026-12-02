# -*- coding: utf-8 -*-
"""Addestra un braccio del test fisso (5/11/2026), SENZA valutare: nessun numero sul test esce prima che tutte le
immagini sintetiche e i controlli siano chiusi (protocollo, sezione 3 e modifica 1).
Impostazioni identiche alla corsa finale (train_detect_fold.py di detect_v3): YOLO26n da COCO, 640 px, 50 epoche
fisse, batch 8, AdamW automatico, stessa augmentation (hsv_h 0), seed e modalita' deterministica, last.pt.
Unica differenza: val=False (la validazione di Ultralytics non deve vedere il test); best.pt si cancella comunque.
Scrive <out>/<braccio>__s<seed>/weights/last.pt e info.json (configurazione, impronta della lista, minuti).
Uso: python3 addestra_tf.py --train <lista.txt> --data-yaml <data.yaml> --braccio R --seed 0 --out <runs> --model yolo26n.pt"""
import argparse, hashlib, json, time
from pathlib import Path

AUG = dict(fliplr=0.5, flipud=0.5, mosaic=1.0, close_mosaic=10, degrees=0.0, translate=0.1,
           scale=0.3, hsv_h=0.0, hsv_s=0.4, hsv_v=0.3, mixup=0.0, erasing=0.0)   # come la corsa finale

ap = argparse.ArgumentParser()
ap.add_argument("--train", required=True); ap.add_argument("--data-yaml", required=True)
ap.add_argument("--braccio", required=True); ap.add_argument("--seed", type=int, required=True)
ap.add_argument("--out", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--epochs", type=int, default=50); ap.add_argument("--workers", type=int, default=4)
ap.add_argument("--test-interno", default="", help="solo per controllare che nessuna foto di test sia in addestramento")
a = ap.parse_args()

from ultralytics import YOLO
import ultralytics

imgs = [p for p in Path(a.train).read_text().split("\n") if p.strip()]
if a.test_interno:
    test = {Path(p).stem for p in Path(a.test_interno).read_text().split() if p.strip()}
    base = {Path(p).stem.split("__")[0] for p in imgs}
    if base & test:
        raise SystemExit(f"ERRORE: foto di test in addestramento: {sorted(base & test)[:5]}")
impronta = hashlib.sha256("\n".join(sorted(Path(p).name for p in imgs)).encode()).hexdigest()[:12]
nome = f"{a.braccio}__s{a.seed}"
out = Path(a.out).resolve()
if (out / nome / "weights" / "last.pt").exists():
    raise SystemExit(f"{nome}: gia' addestrato, salto")
# un tentativo interrotto lascia una cartella senza last.pt: si rifa' da capo (come la corsa finale dal 19/10)
if (out / nome).exists():
    import shutil; shutil.rmtree(out / nome)
yaml = Path(a.data_yaml).read_text()
y2 = out / f"{nome}.yaml"; out.mkdir(parents=True, exist_ok=True)
y2.write_text("\n".join(f"train: {a.train}" if l.startswith("train:") else f"val: {a.train}" if l.startswith("val:") else l
                        for l in yaml.split("\n")))
print(f"{nome}: {len(imgs)} immagini di addestramento, impronta {impronta}", flush=True)
t0 = time.time()
model = YOLO(a.model)
model.train(data=str(y2), epochs=a.epochs, patience=a.epochs, imgsz=640, batch=8, seed=a.seed, deterministic=True,
            workers=a.workers, project=str(out), name=nome, exist_ok=False, plots=False, val=False, **AUG)
sd = Path(model.trainer.save_dir)
(sd / "weights" / "best.pt").unlink(missing_ok=True)
info = dict(braccio=a.braccio, seed=a.seed, immagini=len(imgs), impronta_lista=impronta, lista=a.train,
            epoche=a.epochs, imgsz=640, batch=8, augmentation=AUG, val=False, pesi="last.pt",
            ultralytics=ultralytics.__version__, modello_di_partenza=a.model, minuti=round((time.time() - t0) / 60, 1))
(sd / "info.json").write_text(json.dumps(info, indent=1))
print(f"{nome} finito in {info['minuti']} min: {sd / 'weights' / 'last.pt'}")
