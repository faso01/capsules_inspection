# -*- coding: utf-8 -*-
"""Predizioni di tutti gli approcci sulle foto di prova (protocollo, sezioni 5-6). Si lancia UNA volta, alla fine,
quando tutti i modelli sono addestrati e le etichette del test sono congelate. Scrive un solo JSON che valuta_test.py
legge; nessuna metrica si calcola qui.
Riquadri veri:  test interno = capsule_master (o etichette_test.csv); test esterno = i riquadri del programma congelato
                con lo stato del foglio cieco (prova_finale_abbinate.csv), unico riferimento disponibile per il 30/10.
Contenuto del JSON:
  det[approccio][seed][foto]        riquadri dopo la post-elaborazione v3: [x0,y0,x1,y1] normalizzati, conf, punteggi 3 classi
                                    (R-CN: un'unica classe, punteggi [1,0,0]); seed "ins" = insieme dei 3 (fusione del programma)
  cls1[approccio][seed][capsula]    probabilita' (buona, rotta, vuota) sui riquadri VERI (livello 1)
  cls2[approccio][seed][foto]       probabilita' sui riquadri dell'insieme R-YOLO (livello 2)
  cls2cn[approccio][seed][foto]     probabilita' sui riquadri dell'insieme R-CN (catena K2)
Uso: python predici_test.py --foto-dir <foto> --insieme test_interno|test_esterno|prova_addestramento --modelli <cartella>
     --runs-yolo <cartella con R__s0, ...> --bracci R [R+COPIE ...] --out predizioni.json"""
import argparse, json, time
from pathlib import Path
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps

Q = Path(__file__).resolve().parent
import sys; sys.path.insert(0, str(Q))
import solo_yolo_copia as S

ap = argparse.ArgumentParser()
ap.add_argument("--foto-dir", required=True); ap.add_argument("--insieme", required=True)
ap.add_argument("--modelli", required=True, help="R-CN, C-LR, C-CNN0, C-CNNp")
ap.add_argument("--runs-yolo", default=""); ap.add_argument("--bracci", nargs="*", default=["R"])
ap.add_argument("--etichette", default=str(Q / "capsule_master.csv"))
ap.add_argument("--esterno", nargs="*", default=[], help="i due prova_finale_abbinate.csv (gialle, verdi)")
ap.add_argument("--solo", type=int, default=0, help="solo le prime N foto (collaudo)")
ap.add_argument("--out", required=True); ap.add_argument("--threads", type=int, default=2)
a = ap.parse_args()
import torch; torch.set_num_threads(a.threads)

# ---------- foto e riquadri veri ----------
split = pd.read_csv(Q / "split.csv")
if a.insieme == "test_esterno":
    rif = pd.concat([pd.read_csv(p, sep=";") for p in a.esterno])
    rif["foto"] = rif["foto"].str.replace(".jpg", "", regex=False)
    STATO = {"b": "buona", "r": "rotta_tagliata", "v": "vuota", "buona": "buona", "rotta": "rotta_tagliata",
             "rotta_tagliata": "rotta_tagliata", "vuota": "vuota"}
    veri = pd.DataFrame(dict(foto=rif["foto"], capsule_id=rif["foto"] + "_p" + rif["posizione"].astype(str),
                             stato=rif["stato_vero"].str.strip().str.lower().map(STATO),
                             x0=rif["x0"], y0=rif["y0"], x1=rif["x1"], y1=rif["y1"]))
    assert veri["stato"].notna().all(), "stato_vero non riconosciuto: " + str(rif.loc[veri["stato"].isna().values, "stato_vero"].unique())
else:
    lab = pd.read_csv(a.etichette); lab["stato"] = lab["defect_type"].fillna("buona") if "defect_type" in lab else lab["stato"]
    ins = "addestramento" if a.insieme == "prova_addestramento" else a.insieme
    fotos = set(split.loc[split["insieme"] == ins, "foto"])
    lab = lab[lab["image_id"].isin(fotos)]
    veri = pd.DataFrame(dict(foto=lab["image_id"], capsule_id=lab["capsule_id"], stato=lab["stato"],
                             x0=lab["bbox_x"] - lab["bbox_w"] / 2, y0=lab["bbox_y"] - lab["bbox_h"] / 2,
                             x1=lab["bbox_x"] + lab["bbox_w"] / 2, y1=lab["bbox_y"] + lab["bbox_h"] / 2))
FOTO = sorted(veri["foto"].unique())
if a.solo:
    FOTO = FOTO[: a.solo]
percorso = {p.stem: p for p in Path(a.foto_dir).rglob("*.jpg")}


def apri(f):
    return cv2.cvtColor(np.asarray(ImageOps.exif_transpose(Image.open(percorso[f])).convert("RGB")), cv2.COLOR_RGB2BGR)


def lista(boxes):
    return [dict(xyxy=[round(float(v), 6) for v in b[2]], conf=round(float(b[1]), 5), scores=[round(float(v), 5) for v in b[3]]) for b in boxes]


M = Path(a.modelli)
out = dict(insieme=a.insieme, foto=FOTO, veri=veri[veri["foto"].isin(FOTO)].to_dict("records"), det={}, cls1={}, cls2={})
t0 = time.time()

# ---------- riconoscimento: bracci YOLO ----------
for br in a.bracci:
    pesi = [Path(a.runs_yolo) / f"{br}__s{s}" / "weights" / "last.pt" for s in range(3)]
    pesi = [p for p in pesi if p.exists()]
    if not pesi:
        print("mancano i pesi del braccio", br); continue
    out["det"][br] = {}
    for s, p in enumerate(pesi):
        R = S.Rilevatore([p]); out["det"][br][str(s)] = {f: lista(R.predici(apri(f))) for f in FOTO}
    if len(pesi) == 3:
        R = S.Rilevatore(pesi); out["det"][br]["ins"] = {f: lista(R.predici(apri(f))) for f in FOTO}
    print(f"braccio {br}: {len(pesi)} seed ({time.time() - t0:.0f} s)", flush=True)

# ---------- riconoscimento: R-CN ----------
import det_cnn
cn = sorted(M.glob("R-CN__s*.pt"))
if cn:
    out["det"]["R-CN"] = {}
    liste_cn = {f: [] for f in FOTO}
    for p in cn:
        net = det_cnn.DetNet(); net.load_state_dict(torch.load(p, map_location="cpu")); net.eval()
        d = {}
        for f in FOTO:
            im = apri(f); H, W = im.shape[:2]; ruota = W > H
            iv = np.ascontiguousarray(np.rot90(im)) if ruota else im
            s = cv2.resize(iv, (det_cnn.W_IN, det_cnn.H_IN), interpolation=cv2.INTER_AREA)
            x = det_cnn.normalize(s, np.median(s.reshape(-1, 3), axis=0).astype(np.float32))
            (hm, wh), = det_cnn.heatmaps(net, [x])
            boxes = []
            for cx, cy, w, h, sc in det_cnn.decode(hm, wh, 0.30):
                if ruota:   # inverso della rotazione antioraria di 90 gradi
                    cx, cy, w, h = 1 - cy, cx, h, w
                boxes.append((0, sc, (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2), [1.0, 0.0, 0.0]))
            liste_cn[f].append(boxes)
            d[f] = lista(S.drop_small(boxes, W, H))
        out["det"]["R-CN"][p.stem.split("__s")[1]] = d
    if len(cn) == 3:
        out["det"]["R-CN"]["ins"] = {}
        for f in FOTO:
            H, W = apri(f).shape[:2]
            out["det"]["R-CN"]["ins"][f] = lista(S.drop_small([b for b in S.fondi(liste_cn[f]) if b[1] >= 0.30], W, H))
    print(f"R-CN: {len(cn)} seed ({time.time() - t0:.0f} s)", flush=True)

# ---------- classificatori sui ritagli ----------
from features import crop_features
from common import crop_square, image_bg_lab, CLS_BG_SIZE
import cls_cnn, joblib


def classifica(im, boxes_xyxy):
    """probabilita' (buona, rotta, vuota) di ogni classificatore sui riquadri dati -> {approccio: {seed: array Nx3}}"""
    H, W = im.shape[:2]
    cxcywh = [((b[0] + b[2]) / 2, (b[1] + b[3]) / 2, b[2] - b[0], b[3] - b[1]) for b in boxes_xyxy]
    res = {}
    if not cxcywh:
        return res
    crops = [crop_square(im, *c) for c in cxcywh]
    if (M / "C-LR.joblib").exists():
        lab_bg = image_bg_lab(im, cxcywh)
        X = np.stack([crop_features(c, lab_bg) for c in crops])
        res["C-LR"] = {"0": joblib.load(M / "C-LR.joblib").predict_proba(X)}
    cn0 = sorted(M.glob("C-CNN0__s*.pt"))
    if cn0:
        bgr_bg = det_cnn.estimate_bg(cv2.resize(im, CLS_BG_SIZE, interpolation=cv2.INTER_AREA))
        Xn = np.stack([cls_cnn.normalize(c, bgr_bg) for c in crops]); res["C-CNN0"] = {}
        for p in cn0:
            net = cls_cnn.Net(); net.load_state_dict(torch.load(p, map_location="cpu"))
            res["C-CNN0"][p.stem.split("__s")[1]] = cls_cnn.predict(net, Xn)
    cnp = sorted(M.glob("C-CNNp__s*"))
    if cnp:
        from ultralytics import YOLO
        c224 = []
        for (cx, cy, w, h) in cxcywh:
            s = max(w * W, h * H) * 1.2; x0, y0 = int(cx * W - s / 2), int(cy * H - s / 2); x1, y1 = x0 + int(s), y0 + int(s)
            pad = cv2.copyMakeBorder(im, max(0, -y0), max(0, y1 - H), max(0, -x0), max(0, x1 - W), cv2.BORDER_REFLECT)
            c = pad[y0 + max(0, -y0):y1 + max(0, -y0), x0 + max(0, -x0):x1 + max(0, -x0)]
            c224.append(cv2.resize(c, (224, 224), interpolation=cv2.INTER_AREA))
        res["C-CNNp"] = {}
        for p in cnp:
            mdl = _yolo_cls.setdefault(p, YOLO(str(p / "weights" / "last.pt")))
            ordine = [mdl.names[i] for i in range(len(mdl.names))]
            assert ordine == ["buona", "rotta_tagliata", "vuota"], ordine
            r = mdl.predict(c224, imgsz=224, verbose=False)
            res["C-CNNp"][p.name.split("__s")[1]] = np.stack([x.probs.data.cpu().numpy() for x in r])
    return res


_yolo_cls = {}
ry = out["det"].get("R", {}).get("ins")
for f in FOTO:
    im = apri(f)
    v = veri[veri["foto"] == f]
    for ap_, d in classifica(im, v[["x0", "y0", "x1", "y1"]].values.tolist()).items():
        for s, P in d.items():
            out["cls1"].setdefault(ap_, {}).setdefault(s, {}).update({cid: [round(float(x), 5) for x in p] for cid, p in zip(v["capsule_id"], P)})
    for chiave, sorgente in (("cls2", ry), ("cls2cn", out["det"].get("R-CN", {}).get("ins"))):   # cls2cn: catena K2
        if sorgente is None:
            continue
        bx = [b["xyxy"] for b in sorgente[f]]
        for ap_, d in classifica(im, bx).items():
            for s, P in d.items():
                out.setdefault(chiave, {}).setdefault(ap_, {}).setdefault(s, {})[f] = [dict(xyxy=b, p=[round(float(x), 5) for x in p]) for b, p in zip(bx, P)]
print(f"classificatori fatti ({time.time() - t0:.0f} s)")
Path(a.out).write_text(json.dumps(out))
print("scritto", a.out)
