"""
build_master.py

Unisce in un unico CSV master le capsule di tutte le sessioni:
  * capsules.csv            foto su telo verde: stato, colore e peso vengono dal CSV
  * export CVAT             foto nuove (es. sfondo bianco): stato e colore sono attributi
                            della classe 'capsula' annotati in CVAT

Ogni export CVAT va esportato nel formato "CVAT for images 1.1" (zip o annotations.xml) e si
indica con sessione, sfondo e, facoltativo, il colore delle capsule di quella sessione:
    --cvat bianco_20261013.zip bianco_20261013 bianco
    --cvat bianco_20261014.zip bianco_20261014 bianco giallo
L'attributo 'stato' e' obbligatorio nelle foto nuove (e' la verita' con cui si addestra e si
misura il modello). 'colore' e' facoltativo: se manca si usa il colore indicato dopo lo sfondo,
altrimenti 'nd'.

Se un export contiene foto gia' presenti in capsules.csv (il task verde a cui hai aggiunto le
bolle), le capsule NON vengono duplicate: ogni riquadro CVAT viene abbinato alla riga del CSV
con IoU >= 0.5, e da CVAT si prendono solo la bolla e l'attributo bolla_visibile.

Produce:
  <out>/capsule_master.csv   una riga per capsula, colonne di capsules.csv + 'sfondo' e 'fonte'
  <out>/bolle.csv            una riga per capsula annotata: bolla_visibile, numero di bolle, raggio e
                             volume relativi della bolla (piu' bolle nella stessa capsula si sommano).
                             La bolla puo' essere un'ellisse o, se irregolare, un poligono.

Controllo di orientamento: le dimensioni di ogni foto in CVAT devono coincidere con quelle della
foto raddrizzata secondo l'EXIF, altrimenti le coordinate sarebbero ruotate di 90 gradi.

Uso:
    python build_master.py --csv capsules.csv --raw-dir raw_images --raw-dir foto_bianco_1013 ^
        --cvat bianco_20261013.zip bianco_20261013 bianco ^
        --cvat verde_bolle.zip - verde --out master
(per il task verde la sessione si scrive '-': viene presa dal CSV)
"""

import argparse
import csv
import math
import re
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

from PIL import Image

from det_common import CLASSES, iou

CAPSULE_LABEL = "capsula"
BUBBLE_LABEL = "bolla"
STATE_ALIASES = {"buona": "buona", "ok": "buona", "integra": "buona",
                 "rotta_tagliata": "rotta_tagliata", "rotta": "rotta_tagliata", "tagliata": "rotta_tagliata",
                 "vuota": "vuota"}
VISIBLE_ALIASES = {"si": "si", "sì": "si", "yes": "si", "true": "si", "incerta": "incerta", "no": "no"}
# una checkbox CVAT non spuntata ('false') non distingue "non visibile" da "non esaminata": resta vuota
# valore predefinito consigliato in CVAT per 'stato' e 'colore': se resta cosi', l'import si ferma
PLACEHOLDERS = {"", "da_definire", "?", "nd"}


def norm_key(name):
    """Stessa chiave di make_detect_dataset: minuscolo, senza estensione, underscore ridotti."""
    return re.sub(r"_+", "_", Path(name).stem.lower())


def index_raw(dirs):
    idx = {}
    for d in dirs:
        for p in Path(d).iterdir():
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                k = norm_key(p.name)
                if k in idx and idx[k] != p:
                    raise SystemExit(f"Due foto con lo stesso nome in cartelle diverse: {idx[k]} e {p}")
                idx[k] = p
    return idx


def upright_size(path):
    """(larghezza, altezza) della foto dopo la rotazione indicata dal tag EXIF, senza decodificarla."""
    with Image.open(path) as im:
        w, h = im.size
        o = im.getexif().get(274, 1)
    return (h, w) if o in (5, 6, 7, 8) else (w, h)


def read_cvat_xml(path):
    """Restituisce l'elemento radice di annotations.xml, da zip o da file xml."""
    p = Path(path)
    if p.suffix.lower() == ".zip":
        with zipfile.ZipFile(p) as z:
            names = [n for n in z.namelist() if n.endswith(".xml")]
            if not names:
                raise SystemExit(f"{p}: nessun file .xml nello zip (esporta in 'CVAT for images 1.1')")
            return ET.fromstring(z.read(names[0]))
    return ET.parse(p).getroot()


def attrs(el):
    return {a.get("name"): (a.text or "").strip() for a in el.findall("attribute")}


def polygon_to_ellipse(points):
    """Ellisse equivalente (stessi momenti del secondo ordine) di un poligono: cx, cy, rx, ry, angolo."""
    pts = [tuple(map(float, p.split(","))) for p in points.split(";") if p.strip()]
    n = len(pts)
    a = cx = cy = 0.0
    for i in range(n):
        x0, y0 = pts[i]; x1, y1 = pts[(i + 1) % n]
        cr = x0 * y1 - x1 * y0
        a += cr; cx += (x0 + x1) * cr; cy += (y0 + y1) * cr
    a /= 2
    if abs(a) < 1e-9:
        raise ValueError("poligono degenere")
    cx /= 6 * a; cy /= 6 * a
    # momenti centrali tramite i punti del contorno (approssimazione sufficiente per una bolla quasi ellittica)
    sxx = sum((x - cx) ** 2 for x, _ in pts) / n
    syy = sum((y - cy) ** 2 for _, y in pts) / n
    sxy = sum((x - cx) * (y - cy) for x, y in pts) / n
    tr, det = sxx + syy, sxx * syy - sxy ** 2
    l1 = tr / 2 + math.sqrt(max(0.0, tr * tr / 4 - det)); l2 = tr - l1
    ang = 0.5 * math.degrees(math.atan2(2 * sxy, sxx - syy))
    k = math.sqrt(abs(a) / (math.pi * math.sqrt(max(l1 * l2, 1e-9))))   # scala: area ellisse = area poligono
    return cx, cy, k * math.sqrt(l1), k * math.sqrt(max(l2, 0.0)), ang


def parse_export(path):
    """Lista di foto: dict(name, width, height, boxes=[...], bubbles=[...], other=Counter)."""
    root = read_cvat_xml(path)
    images = []
    for im in root.iter("image"):
        rec = {"name": im.get("name"), "width": int(float(im.get("width"))), "height": int(float(im.get("height"))),
               "boxes": [], "bubbles": [], "other": Counter()}
        for el in im:
            lab = el.get("label")
            if el.tag == "box" and lab == CAPSULE_LABEL:
                x0, y0, x1, y1 = (float(el.get(k)) for k in ("xtl", "ytl", "xbr", "ybr"))
                rec["boxes"].append({"xyxy": (x0, y0, x1, y1), "attrs": attrs(el)})
            elif lab == BUBBLE_LABEL and el.tag == "ellipse":
                rec["bubbles"].append(tuple(float(el.get(k, 0)) for k in ("cx", "cy", "rx", "ry", "rotation")))
            elif lab == BUBBLE_LABEL and el.tag == "polygon":
                rec["bubbles"].append(polygon_to_ellipse(el.get("points")))
            else:
                rec["other"][f"{el.tag}:{lab}"] += 1
        images.append(rec)
    if not images:
        raise SystemExit(f"{path}: nessuna foto nell'export")
    return images


def norm_box(xyxy, W, H):
    x0, y0, x1, y1 = xyxy
    x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(float(W), x1), min(float(H), y1)
    return ((x0 + x1) / 2 / W, (y0 + y1) / 2 / H, (x1 - x0) / W, (y1 - y0) / H)


def xyxy_n(b):
    x, y, w, h = b
    return (x - w / 2, y - h / 2, x + w / 2, y + h / 2)


def assign_bubbles(boxes_xyxy, bubbles, warn, img):
    """Bolle di ogni capsula: il centro di ogni bolla deve cadere nel riquadro (il piu' vicino se piu' d'uno).
    Una capsula puo' avere piu' bolle (aria divisa): si tengono tutte e si sommano dopo."""
    out = defaultdict(list)
    for b in bubbles:
        cx, cy = b[0], b[1]
        cand = [i for i, (x0, y0, x1, y1) in enumerate(boxes_xyxy) if x0 <= cx <= x1 and y0 <= cy <= y1]
        if not cand:
            warn(f"{img}: bolla in ({cx:.0f},{cy:.0f}) fuori da ogni capsula, ignorata")
            continue
        i = min(cand, key=lambda k: math.hypot(cx - (boxes_xyxy[k][0] + boxes_xyxy[k][2]) / 2,
                                               cy - (boxes_xyxy[k][1] + boxes_xyxy[k][3]) / 2))
        out[i].append(b)
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--csv", required=True, help="capsules.csv delle foto su telo verde")
    ap.add_argument("--raw-dir", action="append", required=True, help="cartella di foto originali (ripetibile)")
    ap.add_argument("--cvat", nargs="+", action="append", default=[], metavar="EXPORT SESSIONE SFONDO [COLORE]",
                    help="export CVAT for images 1.1, nome sessione, sfondo e colore facoltativo (ripetibile)")
    ap.add_argument("--out", default="master")
    a = ap.parse_args()

    warnings = []
    warn = lambda s: (warnings.append(s), print("ATTENZIONE:", s))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    raw = index_raw(a.raw_dir)

    with open(a.csv, newline="", encoding="utf-8") as f:
        base = list(csv.DictReader(f))
    fields = list(base[0].keys())
    for extra in ("sfondo", "fonte"):
        if extra not in fields:
            fields.append(extra)
    for r in base:
        r.setdefault("sfondo", "verde"); r["sfondo"] = r["sfondo"] or "verde"; r["fonte"] = "capsules.csv"
    by_img = defaultdict(list)
    for r in base:
        by_img[norm_key(r["image_id"])].append(r)

    master = list(base)
    bubble_rows = []
    for spec in a.cvat:
        if len(spec) not in (3, 4):
            raise SystemExit(f"--cvat vuole EXPORT SESSIONE SFONDO [COLORE], ricevuto: {spec}")
        export, sessione, sfondo = spec[:3]
        colore_sessione = spec[3] if len(spec) == 4 else ""
        n_nd = 0
        imgs = parse_export(export)
        n_new = n_bub = 0
        for rec in imgs:
            key = norm_key(rec["name"]); iid = Path(rec["name"]).stem
            if key not in raw:
                raise SystemExit(f"{export}: foto '{rec['name']}' non trovata nelle cartelle --raw-dir")
            size = upright_size(raw[key])
            if size != (rec["width"], rec["height"]):
                raise SystemExit(f"{rec['name']}: CVAT dice {rec['width']}x{rec['height']}, la foto raddrizzata e' "
                                 f"{size[0]}x{size[1]}. Le coordinate sarebbero ruotate: controlla l'orientamento in CVAT.")
            for k, v in rec["other"].items():
                warn(f"{rec['name']}: {v} oggetti '{k}' ignorati")
            W, H = rec["width"], rec["height"]
            boxes_xyxy = [b["xyxy"] for b in rec["boxes"]]
            bub = assign_bubbles(boxes_xyxy, rec["bubbles"], warn, rec["name"])
            n_bub += sum(len(v) for v in bub.values())

            if key in by_img:
                # foto verde gia' nel CSV: abbino i riquadri CVAT alle righe del CSV, prendo solo le bolle
                rows = by_img[key]
                used, match = set(), {}
                for i, b in enumerate(rec["boxes"]):
                    nb = xyxy_n(norm_box(b["xyxy"], W, H))
                    best, bj = 0.0, -1
                    for j, r in enumerate(rows):
                        if j in used:
                            continue
                        v = iou(nb, xyxy_n(tuple(float(r[c]) for c in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))))
                        if v > best:
                            best, bj = v, j
                    if best >= 0.5:
                        used.add(bj); match[i] = rows[bj]
                    else:
                        warn(f"{rec['name']}: riquadro CVAT n.{i} senza capsula corrispondente nel CSV (IoU {best:.2f})")
                cap_list = [(i, match[i]) for i in sorted(match)]
            else:
                # foto nuova: stato e colore dagli attributi CVAT.
                # Il numero cXX segue la posizione (alto -> basso, poi sinistra -> destra), non l'ordine
                # dell'export: CVAT riordina gli oggetti modificati, e senza questo una riesportazione
                # cambierebbe i nomi delle capsule (successo il 16/10).
                pos = sorted(range(len(rec["boxes"])), key=lambda k: (rec["boxes"][k]["xyxy"][1], rec["boxes"][k]["xyxy"][0]))
                rank = {k: n for n, k in enumerate(pos)}
                cap_list = []
                for i, b in enumerate(rec["boxes"]):
                    at = {k.lower(): v.lower() for k, v in b["attrs"].items()}
                    st = STATE_ALIASES.get(at.get("stato", ""))
                    if st is None:
                        x0, y0 = b["xyxy"][:2]
                        raise SystemExit(f"{rec['name']}: capsula n.{i} (angolo in alto a sinistra a x={x0:.0f}, y={y0:.0f}) "
                                         f"senza 'stato' valido "
                                         f"(trovato '{at.get('stato', '')}'; valori ammessi: {', '.join(CLASSES)})")
                    col = at.get("colore", "")
                    if col in PLACEHOLDERS:          # colore facoltativo: quello della sessione, altrimenti 'nd'
                        col = colore_sessione or "nd"
                        n_nd += col == "nd"
                    x, y, w, h = norm_box(b["xyxy"], W, H)
                    r = {k: "" for k in fields}
                    r.update(capsule_id=f"{iid}_c{rank[i] + 1:02d}", image_id=iid, batch=sessione, color=col,
                             defect_ok=str(st == "buona"), defect_type="" if st == "buona" else st,
                             bbox_x=f"{x:.6f}", bbox_y=f"{y:.6f}", bbox_w=f"{w:.6f}", bbox_h=f"{h:.6f}",
                             sfondo=sfondo, fonte=Path(export).name)
                    master.append(r); n_new += 1
                    cap_list.append((i, r))

            for i, r in cap_list:
                vis = VISIBLE_ALIASES.get(attrs_lower(rec["boxes"][i]).get("bolla_visibile", ""), "")
                bl = bub.get(i, [])
                if not bl and not vis:
                    continue                    # capsula senza informazioni sulla bolla
                x0, y0, x1, y1 = boxes_xyxy[i]
                r_cap = 0.5 * math.sqrt(max(x1 - x0, 1) * max(y1 - y0, 1))
                row = {"capsule_id": r["capsule_id"], "image_id": r["image_id"], "batch": r["batch"],
                       "sfondo": r["sfondo"], "color": r["color"], "stato": r.get("defect_type") or "buona",
                       "weight_g": r.get("weight_g", ""), "bolla_visibile": vis or ("si" if bl else ""),
                       "n_bolle": len(bl), "img_w": W, "img_h": H}
                if bl:
                    big = max(bl, key=lambda q: q[2] * q[3])          # posizione e forma della bolla principale
                    cx, cy, rx, ry, rot = big
                    area = sum(math.pi * q[2] * q[3] for q in bl)     # aria divisa in piu' bolle: aree sommate
                    vol = sum(math.sqrt(q[2] * q[3]) ** 3 for q in bl)  # e volumi (raggio equivalente al cubo) sommati
                    row.update(bolla_cx=f"{cx:.1f}", bolla_cy=f"{cy:.1f}", bolla_rx=f"{rx:.1f}", bolla_ry=f"{ry:.1f}",
                               bolla_rot=f"{rot:.1f}",
                               raggio_bolla_rel=f"{math.sqrt(area / math.pi) / r_cap:.4f}",
                               volume_bolla_rel=f"{vol / r_cap ** 3:.5f}")
                    if vis == "no":
                        warn(f"{rec['name']}: capsula {r['capsule_id']} ha bolla_visibile=no ma una bolla disegnata")
                bubble_rows.append(row)
        print(f"{export}: {len(imgs)} foto, {n_new} capsule nuove, {n_bub} bolle abbinate"
              + (f", {n_nd} capsule senza colore ('nd')" if n_nd else ""))

    with open(out / "capsule_master.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields); w.writeheader(); w.writerows(master)
    bcols = ["capsule_id", "image_id", "batch", "sfondo", "color", "stato", "weight_g", "bolla_visibile", "n_bolle",
             "bolla_cx", "bolla_cy", "bolla_rx", "bolla_ry", "bolla_rot", "raggio_bolla_rel", "volume_bolla_rel",
             "img_w", "img_h"]
    with open(out / "bolle.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=bcols, restval=""); w.writeheader(); w.writerows(bubble_rows)

    per = Counter((r["sfondo"], r["batch"]) for r in master)
    print(f"\n{len(master)} capsule in {out / 'capsule_master.csv'}; {len(bubble_rows)} righe in {out / 'bolle.csv'}")
    for (sf, b), n in sorted(per.items()):
        print(f"  {sf:8s} {b:22s} {n:5d} capsule")
    if warnings:
        print(f"\n{len(warnings)} avvisi (vedi sopra)")


def attrs_lower(box):
    return {k.lower(): v.lower() for k, v in box["attrs"].items()}


if __name__ == "__main__":
    main()
