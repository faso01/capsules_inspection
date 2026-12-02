# -*- coding: utf-8 -*-
"""R-CN, il secondo rilevatore del test fisso (protocollo, sezione 5.1): CenterNet-lite da zero (det_cnn.py della prova 1,
invariato), addestrata sulle sole 103 foto di addestramento. Unica modifica decisa il 4/11: l'ingresso si divide per la
mediana per canale di tutta la foto (invece che per il colore del telo verde). Le foto orizzontali (14/10) si ruotano di
90 gradi in verticale, come gia' tutte le altre (il modello lavora a 168x224). 45 epoche, soglia di decodifica 0,30.
NON si valuta niente qui: la valutazione e' unica, alla fine (valuta_test.py).
Uso:
  python pezzi_conteggio.py prepara --foto-dir <foto> --cache cache
  python pezzi_conteggio.py rcn --seed 0 --cache cache --out modelli"""
# Diviso per la pubblicazione da pezzi_tf.py (test fisso, 5/11/2026): stesso codice, separato per fase.
# Il file usato nel test fisso era unico; le operazioni e le impostazioni sono identiche.
import argparse, json, time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

Q = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("cosa", choices=["prepara", "rcn"])
ap.add_argument("--foto-dir"); ap.add_argument("--cache", default="cache"); ap.add_argument("--out", default="modelli")
ap.add_argument("--seed", type=int, default=0); ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()

split = pd.read_csv(Q / "split.csv")
m = pd.read_csv(Q / "capsule_master.csv"); m["stato"] = m["defect_type"].fillna("buona")
TRAIN = sorted(split.loc[split["insieme"] == "addestramento", "foto"])
STATI = ["buona", "rotta_tagliata", "vuota"]


def foto_bgr(f):
    p = next(Path(a.foto_dir).rglob(f"{f}.jpg"))
    return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(Image.open(p)).convert("RGB")), cv2.COLOR_RGB2BGR)


def verticale(img, boxes):
    """Foto orizzontale -> verticale (rotazione antioraria di 90 gradi), riquadri compresi (come rot_box di detect_v3)."""
    if img.shape[1] <= img.shape[0]:
        return img, boxes, False
    b = boxes.copy(); b[:, 0], b[:, 1], b[:, 2], b[:, 3] = boxes[:, 1], 1 - boxes[:, 0], boxes[:, 3], boxes[:, 2]
    return np.ascontiguousarray(np.rot90(img)), b, True

if a.cosa == "prepara":
    import det_cnn
    cache = Path(a.cache); cache.mkdir(parents=True, exist_ok=True)
    det_imgs, det_boxes = [], []
    t0 = time.time()
    for f in TRAIN:
        im = foto_bgr(f)
        g = m[m["image_id"] == f].sort_values("capsule_id")
        boxes = g[["bbox_x", "bbox_y", "bbox_w", "bbox_h"]].values.astype(np.float32)
        iv, bv, _ = verticale(im, boxes)
        s = cv2.resize(iv, (det_cnn.W_IN, det_cnn.H_IN), interpolation=cv2.INTER_AREA)
        det_imgs.append(det_cnn.normalize(s, np.median(s.reshape(-1, 3), axis=0).astype(np.float32))); det_boxes.append(bv)
    np.savez_compressed(cache / "det.npz", **{f"img_{i}": v for i, v in enumerate(det_imgs)}, **{f"box_{i}": v for i, v in enumerate(det_boxes)})
    print(f"{len(TRAIN)} foto preparate per R-CN in {time.time() - t0:.0f} s")

else:   # rcn
    import torch, det_cnn
    torch.set_num_threads(a.threads)
    z = np.load(Path(a.cache) / "det.npz"); n = len([k for k in z.files if k.startswith("img_")])
    imgs = [z[f"img_{i}"] for i in range(n)]; boxes = [z[f"box_{i}"] for i in range(n)]
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); t0 = time.time()
    net = det_cnn.train(imgs, boxes, epochs=45, seed=a.seed, log=print)
    torch.save(net.state_dict(), out / f"R-CN__s{a.seed}.pt")
    (out / f"R-CN__s{a.seed}.json").write_text(json.dumps(dict(foto=n, epoche=45, soglia=0.30, seed=a.seed, ingresso="foto verticale 168x224 / mediana per canale x 0,5", minuti=round((time.time() - t0) / 60, 1))))
    print("fatto R-CN seed", a.seed)
