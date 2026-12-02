"""Funzioni condivise fra addestramento e inferenza (devono restare identiche nei due casi)."""
import cv2, numpy as np

CROP_SIZE = 128          # lato del crop passato a classificatore e modello colore
CROP_MARGIN = 0.10       # margine attorno alla box, per lato
CLS_BG_SIZE = (336, 448)  # risoluzione su cui si stima lo sfondo per normalizzare i crop


def crop_square(img, cx, cy, w, h, size=CROP_SIZE, margin=CROP_MARGIN):
    """Crop quadrato centrato sulla box (coordinate normalizzate cx,cy,w,h), con margine e bordo riflesso."""
    H, W = img.shape[:2]
    s = max(w * W, h * H) * (1 + 2 * margin)
    x0, y0 = int(cx * W - s / 2), int(cy * H - s / 2)
    x1, y1 = int(cx * W + s / 2), int(cy * H + s / 2)
    pt, pb, pl, pr = max(0, -y0), max(0, y1 - H), max(0, -x0), max(0, x1 - W)
    pad = cv2.copyMakeBorder(img, pt, pb, pl, pr, cv2.BORDER_REFLECT)
    c = pad[y0 + pt:y1 + pt, x0 + pl:x1 + pl]
    return cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)


def image_bg_lab(img, boxes_norm):
    """Colore Lab dello sfondo: mediana dei pixel fuori dalle box (box normalizzate cx,cy,w,h),
    calcolata sulla foto ridotta a CLS_BG_SIZE. In addestramento si usano le box annotate,
    in inferenza quelle trovate dal detector."""
    from features import bg_lab
    s = cv2.resize(img, CLS_BG_SIZE, interpolation=cv2.INTER_AREA); H, W = s.shape[:2]
    px = [(int((cx - w / 2) * W), int((cy - h / 2) * H), int((cx + w / 2) * W), int((cy + h / 2) * H)) for cx, cy, w, h in boxes_norm]
    return bg_lab(s, px)
