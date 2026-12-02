# -*- coding: utf-8 -*-
"""Classificatori di stato del test fisso sulle foto reali (protocollo, sezione 5.2), addestrati sulle sole 103 foto di
addestramento. NON si valuta niente qui: la valutazione e' unica, alla fine (valuta_test.py).
  C-LR    110 feature (features.py) sui ritagli 128 px dei riquadri veri + regressione logistica C 0,3, classi bilanciate
  C-CNN0  CNN da zero sui ritagli 64x64 normalizzati sullo sfondo (cls_cnn.py della prova 3, invariato), 22 epoche
  C-CNNp  i ritagli quadrati 224 px (lato 1,2 volte il riquadro) per YOLO26n-cls, che si addestra con addestra_cls.py
Uso:
  python pezzi_stato.py prepara --foto-dir <foto> --cache cache
  python pezzi_stato.py clr --cache cache --out modelli
  python pezzi_stato.py ccnn0 --seed 0 --cache cache --out modelli
  python pezzi_stato.py ritagli224 --foto-dir <foto> --out dataset_cls"""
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
ap.add_argument("cosa", choices=["prepara", "clr", "ccnn0", "ritagli224"])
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
    from features import crop_features
    from common import crop_square, image_bg_lab, CLS_BG_SIZE
    cache = Path(a.cache); cache.mkdir(parents=True, exist_ok=True)
    X, crops, bgs, y, ids = [], [], [], [], []
    t0 = time.time()
    for f in TRAIN:
        im = foto_bgr(f)
        g = m[m["image_id"] == f].sort_values("capsule_id")
        boxes = g[["bbox_x", "bbox_y", "bbox_w", "bbox_h"]].values.astype(np.float32)
        lab_bg = image_bg_lab(im, boxes)
        bgr_bg = det_cnn.estimate_bg(cv2.resize(im, CLS_BG_SIZE, interpolation=cv2.INTER_AREA))
        for r in g.itertuples():
            c = crop_square(im, r.bbox_x, r.bbox_y, r.bbox_w, r.bbox_h)
            X.append(crop_features(c, lab_bg)); crops.append(c); bgs.append(bgr_bg); y.append(STATI.index(r.stato)); ids.append(r.capsule_id)
    np.savez_compressed(cache / "train.npz", X=np.stack(X), crops=np.stack(crops), bgs=np.stack(bgs), y=np.array(y), ids=np.array(ids))
    print(f"{len(TRAIN)} foto, {len(y)} capsule (buone, rotte, vuote) = {np.bincount(y, minlength=3).tolist()} in {time.time() - t0:.0f} s")

elif a.cosa == "clr":
    import joblib
    from sklearn.linear_model import LogisticRegression
    from sklearn.preprocessing import StandardScaler
    from sklearn.pipeline import make_pipeline
    z = np.load(Path(a.cache) / "train.npz")
    cls = make_pipeline(StandardScaler(), LogisticRegression(C=0.3, max_iter=4000, class_weight="balanced")).fit(z["X"], z["y"])
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); joblib.dump(cls, out / "C-LR.joblib")
    print("fatto C-LR su", len(z["y"]), "capsule")

elif a.cosa == "ccnn0":
    import torch, cls_cnn
    torch.set_num_threads(a.threads)
    z = np.load(Path(a.cache) / "train.npz")
    Xn = np.stack([cls_cnn.normalize(c, b) for c, b in zip(z["crops"], z["bgs"])])
    t0 = time.time(); net = cls_cnn.train(Xn, z["y"], epochs=22, seed=a.seed)
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True); torch.save(net.state_dict(), out / f"C-CNN0__s{a.seed}.pt")
    print(f"fatto C-CNN0 seed {a.seed} in {(time.time() - t0) / 60:.1f} min")

else:   # ritagli224 per YOLO26n-cls: cartelle train/<stato>/ (val = stessa cartella: il test non si tocca)
    out = Path(a.out)
    for f in TRAIN:
        im = foto_bgr(f); H, W = im.shape[:2]
        for r in m[m["image_id"] == f].itertuples():
            s = max(r.bbox_w * W, r.bbox_h * H) * 1.2
            x0, y0 = int(r.bbox_x * W - s / 2), int(r.bbox_y * H - s / 2); x1, y1 = x0 + int(s), y0 + int(s)
            pad = cv2.copyMakeBorder(im, max(0, -y0), max(0, y1 - H), max(0, -x0), max(0, x1 - W), cv2.BORDER_REFLECT)
            c = pad[y0 + max(0, -y0):y1 + max(0, -y0), x0 + max(0, -x0):x1 + max(0, -x0)]
            d = out / "train" / r.stato; d.mkdir(parents=True, exist_ok=True)
            cv2.imwrite(str(d / f"{r.capsule_id}.jpg"), cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 95])
    n = {s: len(list((out / "train" / s).glob("*.jpg"))) for s in STATI}
    print("ritagli 224:", n)
