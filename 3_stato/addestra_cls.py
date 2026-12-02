# -*- coding: utf-8 -*-
"""C-CNNp (protocollo, sezione 5.2): YOLO26n-cls preaddestrato su ImageNet, rifinito sui ritagli 224 px dei riquadri
veri delle 103 foto di addestramento. 30 epoche fisse, ribaltamenti, luminosita' e saturazione come YOLO (hsv_h 0),
niente cancellature casuali ne' autoaugment, seed e modalita' deterministica, val=False, last.pt. Nessuna valutazione.
Uso: python addestra_cls.py --dati dataset_cls --seed 0 --out modelli [--device cpu|0] [--epoche 30]"""
import argparse, json, shutil, time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--dati", required=True); ap.add_argument("--seed", type=int, required=True); ap.add_argument("--out", required=True)
ap.add_argument("--device", default="cpu"); ap.add_argument("--epoche", type=int, default=30); ap.add_argument("--workers", type=int, default=2)
ap.add_argument("--modello", default="yolo26n-cls.pt")
a = ap.parse_args()
from ultralytics import YOLO
import ultralytics
dati = Path(a.dati).resolve()
if not (dati / "val").exists():          # Ultralytics vuole una cartella val: e' la stessa di train, il test non si tocca
    (dati / "val").symlink_to(dati / "train", target_is_directory=True)
out = Path(a.out).resolve(); nome = f"C-CNNp__s{a.seed}"
if (out / nome).exists():
    shutil.rmtree(out / nome)
t0 = time.time()
m = YOLO(a.modello)
m.train(data=str(dati), epochs=a.epoche, patience=a.epoche, imgsz=224, batch=32, seed=a.seed, deterministic=True,
        workers=a.workers, device=a.device, project=str(out), name=nome, exist_ok=False, plots=False, val=False,
        fliplr=0.5, flipud=0.5, hsv_h=0.0, hsv_s=0.4, hsv_v=0.3, erasing=0.0, auto_augment=None)
sd = Path(m.trainer.save_dir); (sd / "weights" / "best.pt").unlink(missing_ok=True)
(sd / "info.json").write_text(json.dumps(dict(modello=a.modello, seed=a.seed, epoche=a.epoche, imgsz=224, batch=32,
                                              ultralytics=ultralytics.__version__, minuti=round((time.time() - t0) / 60, 1)), indent=1))
print(f"{nome} finito in {(time.time() - t0) / 60:.1f} min")
