"""solo_yolo.py - parte comune del programma di riferimento "solo YOLO" (27/10/2026).

Dalla foto allo stato di ogni capsula e, per le gialle buone, alla quota d'aria e al peso stimato.
Tutto con YOLO:
  1. detection: i 3 modelli YOLO26n finali (final_all, seed 0, 1, 2); riquadri fusi e punteggi delle 3 classi
     mediati, come l'"insieme" della corsa finale. Post-elaborazione validata: conf 0,25, NMS agnostica,
     filtro 0,4, regola del bordo 0,75.
  2. decisione a tre vie sul punteggio di difetto p = (rotta + vuota) / (buona + rotta + vuota):
     p <= 0,1 buona, p >= 0,9 scarta, in mezzo "da ricontrollare" (persona).
  3. gialle buone: ritaglio come in addestramento, YOLO26n-seg disegna la bolla;
     bolla = raggio della bolla / scala della foto (mediana di 1/2 radice(w h) dei riquadri);
     quota d'aria = 100 bolla^2 (% della capsula tipica vista dall'alto); classe poca/media/molta;
     peso ~ a + b bolla (retta del 28/7).
Le stesse funzioni servono al programma (capsule_yolo.py) e alla valutazione (valuta_catena.py):
quello che si misura e' esattamente quello che gira nella dimostrazione."""
import json, math
from pathlib import Path
import cv2, numpy as np

CLASSI = ["buona", "rotta_tagliata", "vuota"]
CONF = 0.25            # soglia sui riquadri (dopo la fusione)
CONF_RACCOLTA = 0.01   # i modelli predicono a 0,01 e si filtra dopo, come preds.json della corsa finale
FILTRO = 0.4           # scarta i riquadri col lato minore < 0,4 della capsula tipica
BORDO = 0.75           # regola del bordo (P5)
IOU_FUSIONE = 0.55
BANDA = (0.1, 0.9)     # decisione a tre vie
MARGINE = 0.10         # ritaglio della bolla: lato = lato maggiore del riquadro x 1,2
LATO = 320             # lato del ritaglio per YOLO-seg
BOLLA_CONF_MIN = 0.5   # sotto questa confidenza la bolla e' "incerta": niente aria ne' peso (27/10: 1 capsula su 578;
                       # tutte le altre hanno confidenza >= 0,85). Aggiunta dopo la validazione, non cambia i numeri.


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0.0


def drop_small(preds, w, h, ratio=FILTRO, edge_ratio=BORDO, edge=0.01):
    """Come detect_v3/det_common.drop_small (coordinate normalizzate): scarta riquadri troppo piccoli
    e, sul bordo, quelli col lato minore < edge_ratio della capsula tipica."""
    if not preds:
        return []
    sides = lambda b: ((b[2] - b[0]) * w, (b[3] - b[1]) * h)
    sure = [p for p in preds if p[1] >= 0.5] or list(preds)
    big = sorted(max(sides(p[2])) for p in sure); ref = big[len(big) // 2]
    out = []
    for p in preds:
        m = min(sides(p[2]))
        if ratio > 0 and m < ratio * ref:
            continue
        x0, y0, x1, y1 = p[2]
        if edge_ratio > 0 and (x0 < edge or y0 < edge or x1 > 1 - edge or y1 > 1 - edge) and m < edge_ratio * ref:
            continue
        out.append(p)
    return out


def fondi(liste, thr=IOU_FUSIONE):
    """Fusione dei riquadri di piu' modelli (come fin3_check.fuse): grappoli con IoU >= thr, al massimo
    un riquadro per modello; coordinate mediate pesando la confidenza; punteggi sommati / n. modelli."""
    nm = len(liste)
    allb = sorted([(k, b) for k, pp in enumerate(liste) for b in pp], key=lambda kb: -kb[1][1])
    clusters = []
    for k, b in allb:
        best, bc = 0.0, None
        for c in clusters:
            if k in c["models"]:
                continue
            v = iou(c["box"], b[2])
            if v > best:
                best, bc = v, c
        if bc is not None and best >= thr:
            bc["models"].add(k); bc["members"].append(b)
            w = np.array([mb[1] for mb in bc["members"]]); xy = np.array([mb[2] for mb in bc["members"]])
            bc["box"] = tuple((xy * w[:, None]).sum(0) / w.sum())
        else:
            clusters.append(dict(models={k}, members=[b], box=tuple(b[2])))
    out = []
    for c in clusters:
        sc = np.zeros(3)
        for mb in c["members"]:
            sc += np.array(mb[3])
        sc /= nm
        out.append((int(sc.argmax()), float(sc.max()), c["box"], list(sc)))
    return out


def decidi(scores, banda=BANDA):
    """-> (stato, p, difetto): stato in {'buona', 'scarta', 'ricontrolla'}; difetto = rotta_tagliata o vuota."""
    s = np.asarray(scores, float); p = float((s[1] + s[2]) / max(s.sum(), 1e-9))
    difetto = CLASSI[1] if s[1] >= s[2] else CLASSI[2]
    if p <= banda[0]:
        return "buona", p, difetto
    if p >= banda[1]:
        return "scarta", p, difetto
    return "ricontrolla", p, difetto


class Rilevatore:
    """I modelli di detection; predici(img BGR) -> riquadri [(classe, conf, (x0,y0,x1,y1) normalizzate, punteggi)]."""

    def __init__(self, pesi, imgsz=640, device=None):
        from ultralytics import YOLO
        self.models = [YOLO(str(p)) for p in pesi]; self.imgsz = imgsz; self.device = device

    def _uno(self, model, img):
        # punteggi delle 3 classi letti dentro la NMS di ultralytics (come det_common.predict_with_scores)
        from ultralytics.utils import nms
        orig = nms.non_max_suppression; store = {}

        def wrap(prediction, *a, **k):
            k["return_idxs"] = True
            out, keep = orig(prediction, *a, **k)
            p = prediction[0] if isinstance(prediction, (list, tuple)) else prediction
            nc = p.shape[1] - 4
            store["scores"] = [p[b, 4:4 + nc, :].T[ix.view(-1).long()].float().cpu().numpy() for b, ix in enumerate(keep)]
            return out
        nms.non_max_suppression = wrap
        try:
            r = model.predict(img, imgsz=self.imgsz, conf=CONF_RACCOLTA, agnostic_nms=True, verbose=False, device=self.device)[0]
        finally:
            nms.non_max_suppression = orig
        if r.boxes is None or not len(r.boxes):
            return []
        sc = store["scores"][0]
        if len(sc) != len(r.boxes):
            raise RuntimeError("punteggi delle classi non allineati ai riquadri")
        return [(int(c), float(s), tuple(b), [float(x) for x in v])
                for c, s, b, v in zip(r.boxes.cls.tolist(), r.boxes.conf.tolist(), r.boxes.xyxyn.tolist(), sc)]

    def predici(self, img):
        liste = [self._uno(m, img) for m in self.models]
        boxes = liste[0] if len(liste) == 1 else fondi(liste)
        h, w = img.shape[:2]
        return drop_small([b for b in boxes if b[1] >= CONF], w, h)


def ordine_lettura(boxes):
    """Riquadri in ordine di lettura (righe dall'alto, ogni riga da sinistra): numeri delle capsule leggibili."""
    if not boxes:
        return []
    alt = float(np.median([b[2][3] - b[2][1] for b in boxes]))
    resto = sorted(boxes, key=lambda b: (b[2][1] + b[2][3]) / 2)
    righe, cur = [], [resto[0]]
    for b in resto[1:]:
        if (b[2][1] + b[2][3]) / 2 - (cur[0][2][1] + cur[0][2][3]) / 2 > 0.5 * alt:
            righe.append(cur); cur = [b]
        else:
            cur.append(b)
    righe.append(cur)
    return [b for r in righe for b in sorted(r, key=lambda b: (b[2][0] + b[2][2]) / 2)]


def scala_foto(boxes, w, h):
    """Scala della foto: mediana di 1/2 radice(larghezza x altezza) dei riquadri, in pixel."""
    return float(np.median([0.5 * math.sqrt((b[2][2] - b[2][0]) * w * (b[2][3] - b[2][1]) * h) for b in boxes])) if boxes else float("nan")


def ritaglio(img, box_n, lato=LATO):
    """Ritaglio quadrato centrato sul riquadro, lato = lato maggiore x 1,2, ridotto a 'lato' px
    (stessa geometria e stessa interpolazione dei ritagli di addestramento). Ritorna (ritaglio, lato in px della foto, x0, y0)."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box_n[0] * w, box_n[1] * h, box_n[2] * w, box_n[3] * h
    side = max(x1 - x0, y1 - y0) * (1 + 2 * MARGINE); cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    k = lato / side; ox, oy = cx - side / 2, cy - side / 2
    M = np.float32([[k, 0, -ox * k], [0, k, -oy * k]])
    return cv2.warpAffine(img, M, (lato, lato), flags=cv2.INTER_AREA, borderMode=cv2.BORDER_REFLECT), side, ox, oy


_AVANTI = [lambda x: x, lambda x: x[:, ::-1], lambda x: x[::-1, :], lambda x: np.rot90(x, 1)]
_INDIETRO = [lambda m: m, lambda m: m[:, ::-1], lambda m: m[::-1, :], lambda m: np.rot90(m, -1)]


class Bolla:
    """YOLO26n-seg della bolla. misura(ritagli) -> [(area in px del ritaglio, maschera binaria, confidenza)] con la
    media su 4 orientamenti (tta=True, come nella validazione) o un solo passaggio (tta=False, piu' veloce).
    confidenza = la piu' alta tra le bolle trovate nel ritaglio dritto (0 se nessuna)."""

    def __init__(self, pesi, conf=0.25, tta=True, device=None):
        from ultralytics import YOLO
        self.model = YOLO(str(pesi)); self.conf = conf; self.tta = tta; self.device = device

    def misura(self, crops):
        if not crops:
            return []
        fs = range(4) if self.tta else range(1)
        batch = [np.ascontiguousarray(_AVANTI[t](c)) for c in crops for t in fs]
        res = self.model.predict(batch, imgsz=LATO, conf=self.conf, retina_masks=True, verbose=False, device=self.device)
        out, n = [], len(fs)
        for j, c in enumerate(crops):
            ms, conf0 = [], 0.0
            for t in fs:
                r = res[n * j + t]; S = c.shape[0]
                u = np.zeros((S, S), bool)
                if r.masks is not None and len(r.boxes):
                    keep = (r.boxes.conf >= self.conf).cpu().numpy()
                    if keep.any():
                        u = (r.masks.data.cpu().numpy()[keep] > 0.5).any(0)
                        if t == 0:
                            conf0 = float(r.boxes.conf.max())
                        if u.shape != (S, S):
                            u = cv2.resize(u.astype(np.uint8), (S, S), interpolation=cv2.INTER_NEAREST) > 0
                ms.append(_INDIETRO[t](u).astype(np.float32))
            soft = np.mean(ms, 0)
            out.append((float(soft.sum()), soft >= 0.5, conf0))
        return out


def bolla_da_area(area_px, side, scala, lato=LATO):
    """raggio della bolla (radice(area / pi), in pixel della foto) diviso la scala della foto"""
    return math.sqrt(area_px / math.pi) * (side / lato) / scala


class Taratura:
    """Retta del peso e soglie delle classi di aria, da taratura.json."""

    def __init__(self, path):
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        self.a, self.b = d["retta"]; self.t1, self.t2 = d["terzili_aria_28_7"]; self.origine = d.get("origine", "")

    def peso(self, bolla):
        return self.a + self.b * bolla

    @staticmethod
    def aria(bolla):
        return 100.0 * bolla ** 2

    def classe(self, aria, soglie=None):
        t1, t2 = soglie or (self.t1, self.t2)
        return "poca" if aria < t1 else ("media" if aria < t2 else "molta")


def tinta(img, box_n):
    """Tonalita' mediana (0-180, OpenCV) della parte centrale del riquadro, pixel non grigi."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = box_n[0] * w, box_n[1] * h, box_n[2] * w, box_n[3] * h
    cx, cy, rx, ry = (x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0) * 0.2, (y1 - y0) * 0.2
    c = img[int(max(0, cy - ry)):int(cy + ry) + 1, int(max(0, cx - rx)):int(cx + rx) + 1]
    if c.size == 0:
        return float("nan")
    hsv = cv2.cvtColor(c, cv2.COLOR_BGR2HSV).reshape(-1, 3)
    hsv = hsv[(hsv[:, 1] > 50) & (hsv[:, 2] > 50)]
    return float(np.median(hsv[:, 0])) if len(hsv) >= 20 else float("nan")


def colore_da_tinte(tinte):
    """Colore delle capsule di una foto (o di un video) dal primo quartile delle tonalita' delle capsule.
    Tarato sulle foto del telo verde (per foto: giallo <= 58, verde 64-71, blu >= 75): margini stretti,
    quindi quando il colore e' noto conviene dirlo al programma (--colore)."""
    t = [x for x in tinte if x == x]
    if len(t) < 3:
        return "?"
    q = float(np.percentile(t, 25))
    return "giallo" if q < 61 else ("verde" if q < 73.5 else "blu")
