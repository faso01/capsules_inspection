"""Funzioni comuni per il detector a 3 classi (buona / rotta_tagliata / vuota)."""

import csv
import hashlib
import math
from collections import defaultdict
from pathlib import Path

CLASSES = ["buona", "rotta_tagliata", "vuota"]
K = len(CLASSES)          # la classe K indica "nessun riquadro" nelle matrici
BG = K


def row_class(r):
    """Classe di una riga del CSV master: 'buona' oppure il tipo di difetto."""
    d = (r.get("defect_type") or "").strip()
    return d if d else "buona"


def read_capsules(csv_path):
    """Righe del CSV con riquadro popolato. Controlla classi e coordinate."""
    rows = []
    with open(csv_path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if not (r.get("bbox_x") or "").strip():
                continue
            c = row_class(r)
            if c not in CLASSES:
                raise SystemExit(f"Classe sconosciuta '{c}' per {r['capsule_id']}")
            x, y, w, h = (float(r[k]) for k in ("bbox_x", "bbox_y", "bbox_w", "bbox_h"))
            x0, y0, x1, y1 = x - w / 2, y - h / 2, x + w / 2, y + h / 2
            if min(x0, y0) < -0.005 or max(x1, y1) > 1.005 or w <= 0 or h <= 0:
                raise SystemExit(f"Riquadro fuori dalla foto per {r['capsule_id']}: {x, y, w, h}")
            if min(x0, y0) < 0 or max(x1, y1) > 1:      # sbordo da arrotondamento: si riporta dentro
                x0, y0, x1, y1 = max(0.0, x0), max(0.0, y0), min(1.0, x1), min(1.0, y1)
                x, y, w, h = (x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0
            rows.append({"capsule_id": r["capsule_id"], "image_id": r["image_id"],
                         "batch": r["batch"], "color": r["color"],
                         # v2: sfondo della foto. Il capsules.csv originale non ha la colonna: e' tutto telo verde
                         "sfondo": (r.get("sfondo") or "verde").strip(),
                         "cls": CLASSES.index(c), "box": (x, y, w, h)})
    return rows


def count_matrix(m):
    """(capsule vere, riquadri predetti) di una foto, dalla sua matrice (K+1)x(K+1)."""
    true_n = sum(sum(m[i]) for i in range(K))
    pred_n = sum(m[i][j] for i in range(K + 1) for j in range(K))
    return true_n, pred_n


def group_by_image(rows):
    g = defaultdict(list)
    for r in rows:
        g[r["image_id"]].append(r)
    return g


def label_text(items):
    return "".join(f"{r['cls']} {r['box'][0]:.6f} {r['box'][1]:.6f} {r['box'][2]:.6f} {r['box'][3]:.6f}\n"
                   for r in items)


def read_label_file(path):
    """Legge un file di etichette YOLO -> lista di (classe, xyxy normalizzato)."""
    out = []
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().split("\n"):
        t = line.split()
        if len(t) != 5:
            continue
        c, x, y, w, h = int(t[0]), *map(float, t[1:])
        out.append((c, (x - w / 2, y - h / 2, x + w / 2, y + h / 2)))
    return out


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union > 0 else 0.0


def match_photo(gts, preds, iou_thr=0.5):
    """gts: [(cls, xyxy)], preds: [(cls, conf, xyxy)] -> matrice (K+1)x(K+1)
    righe = classe vera (K = nessuna), colonne = classe predetta (K = nessuna).
    L'abbinamento e' per posizione (IoU >= soglia, indifferente alla classe),
    dai riquadri con confidenza piu' alta; poi si confrontano le classi."""
    m = [[0] * (K + 1) for _ in range(K + 1)]
    used = set()
    for pc, _, pb in sorted(preds, key=lambda p: -p[1]):
        best, bi = 0.0, -1
        for i, (gc, gb) in enumerate(gts):
            if i in used:
                continue
            v = iou(gb, pb)
            if v > best:
                best, bi = v, i
        if bi >= 0 and best >= iou_thr:
            used.add(bi)
            m[gts[bi][0]][pc] += 1
        else:
            m[BG][pc] += 1
    for i, (gc, _) in enumerate(gts):
        if i not in used:
            m[gc][BG] += 1
    return m


def add_matrices(a, b):
    return [[x + y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


def zero_matrix():
    return [[0] * (K + 1) for _ in range(K + 1)]


def summarize_matrix(m):
    """Numeri chiave per capsula, dalla matrice (K+1)x(K+1)."""
    gt_def = sum(m[1]) + sum(m[2])
    gt_good = sum(m[0])
    fn_missed = m[1][BG] + m[2][BG]
    fn_as_good = m[1][0] + m[2][0]
    fp_flagged = m[0][1] + m[0][2]
    out = {
        "capsule_vere": gt_def + gt_good,
        "difettose_vere": gt_def, "buone_vere": gt_good,
        "FN_totali": fn_missed + fn_as_good,
        "FN_non_trovate": fn_missed, "FN_giudicate_buone": fn_as_good,
        "FP_buone_scartate": fp_flagged,
        "buone_non_trovate": m[0][BG],
        "scambi_tra_difetti": m[1][2] + m[2][1],
        "riquadri_in_piu_difetto": m[BG][1] + m[BG][2],
        "riquadri_in_piu_buona": m[BG][0],
        "recall": {CLASSES[c]: (m[c][c] / sum(m[c]) if sum(m[c]) else None) for c in range(K)},
    }
    return out


def wilson(k, n, z=1.96):
    """Intervallo di Wilson al 95% per una proporzione k/n."""
    if n == 0:
        return (None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def fingerprint(paths):
    h = hashlib.sha1()
    for p in sorted(map(str, paths)):
        h.update(Path(p).name.encode())
        lp = Path(p).parent.parent / "labels" / (Path(p).stem + ".txt")
        h.update(lp.read_bytes() if lp.exists() else b"")
    return h.hexdigest()[:12]


def drop_small(preds, w, h, ratio, edge_ratio=0.0, edge=0.01):
    """Scarta i riquadri troppo piccoli o stretti per essere una capsula (angoli scuri,
    segni a pennarello). preds: lista (classe, conf, (x1,y1,x2,y2)); le coordinate sono
    normalizzate se w,h sono la dimensione della foto, in pixel se w=h=1.
    Riferimento = mediana del lato maggiore dei riquadri con conf >= 0.5 (o di tutti).

    v3, regola del bordo (P5, 16/10): con edge_ratio > 0, un riquadro che tocca il bordo
    della foto (entro 'edge', frazione del lato) deve avere il lato minore >= edge_ratio volte
    il riferimento. In queste foto una capsula sul bordo e' comunque quasi tutta visibile
    (rapporto >= 0,81 misurato); i segni a L del telo stanno sotto 0,69. Per questa regola le
    coordinate devono essere NORMALIZZATE (w, h = dimensione della foto)."""
    if (ratio <= 0 and edge_ratio <= 0) or not preds:
        return list(preds)
    if edge_ratio > 0 and w == 1 and h == 1:
        raise ValueError("regola del bordo: servono coordinate normalizzate e w, h della foto")
    def sides(b):
        return (b[2] - b[0]) * w, (b[3] - b[1]) * h
    sure = [p for p in preds if p[1] >= 0.5] or list(preds)
    big = sorted(max(sides(p[2])) for p in sure)
    ref = big[len(big) // 2]
    out = []
    for p in preds:
        m = min(sides(p[2]))
        if ratio > 0 and m < ratio * ref:
            continue
        if edge_ratio > 0:
            x0, y0, x1, y1 = p[2]
            if (x0 < edge or y0 < edge or x1 > 1 - edge or y1 > 1 - edge) and m < edge_ratio * ref:
                continue
        out.append(p)
    return out


def predict_with_scores(model, sources, imgsz, conf, agnostic=True):
    """Come model.predict su ogni sorgente (percorso o immagine PIL), ma per ogni riquadro
    restituisce anche i punteggi di TUTTE e tre le classi, letti dentro la NMS di ultralytics
    (servono per il punteggio di difetto e per la media di piu' modelli).
    Ritorna una lista, una voce per sorgente: dict(shape=(h, w), boxes=[dict(cls, conf, xyxyn, scores)])."""
    from ultralytics.utils import nms
    orig = nms.non_max_suppression
    store = {}

    def wrap(prediction, *a, **k):
        k["return_idxs"] = True
        out, keep = orig(prediction, *a, **k)
        p = prediction[0] if isinstance(prediction, (list, tuple)) else prediction
        nc = p.shape[1] - 4
        store["scores"] = [p[b, 4:4 + nc, :].T[ix.view(-1).long()].float().cpu().numpy() for b, ix in enumerate(keep)]
        return out

    nms.non_max_suppression = wrap
    try:
        res = []
        for src in sources:
            store.clear()
            r = model.predict(src, imgsz=imgsz, conf=conf, agnostic_nms=agnostic, verbose=False)[0]
            sc = store["scores"][0]
            boxes = []
            if r.boxes is not None and len(r.boxes):
                if len(sc) != len(r.boxes):
                    raise RuntimeError("punteggi delle classi non allineati ai riquadri")
                for c, s, b, v in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxyn.tolist(), sc):
                    boxes.append(dict(cls=int(c), conf=float(s), xyxyn=tuple(b), scores=[float(x) for x in v]))
            res.append(dict(shape=tuple(r.orig_shape[:2]), boxes=boxes))
        return res
    finally:
        nms.non_max_suppression = orig
