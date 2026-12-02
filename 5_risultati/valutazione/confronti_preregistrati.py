# -*- coding: utf-8 -*-
"""Estrae dalle uscite di valuta_test.py i soli confronti scritti nel protocollo prima della valutazione, con il loro esito
secondo la regola gia' fissata. Non calcola misure nuove: legge riconoscimento_*.csv, stato_*.csv, confronti_*.csv.
Confronti (protocollo 5.1, 5.2, 7.1 ter, modifica 7, modifica 9, modifica 11):
  D1  riconoscimento, errori: R-YOLO (R) contro R-CN.
  D2  stato, livello 1 e livello 2: C-YOLO[R] contro C-LR, C-CNN0, C-CNNp, e i classificatori tra loro;
      catene: K1 (C-YOLO[R] livello 2) contro K2 (C-LR sui riquadri di R-CN).
  D3  bracci (C-YOLO del braccio sui propri riquadri, livello 1): R+COPIE/R, R+FLUX/R, R+CLASSICO/R, R+FLUX/R+CLASSICO,
      R+FLUX+CLASSICO contro il migliore dei due (media dei seed dell'AUC media piu' alta; modifica 11).
  B   esplorativo (modifica 7): R+G4CL/R+COPIE74 (principale), R+COPIE74/R, R+G4CL/R.
  DF  esplorativo (modifica 9): R+DF/R+G4CLK (principale), R+DF/R+COPIE74.
Esito per i bracci: "il primo aiuta" se il primo domina sui seed (AUC media del test interno) e le sue buone scartate (media
dei seed) non superano di piu' di 10 quelle del secondo; "il primo peggiora" se domina il secondo; altrimenti "non
distinguibile" (o "domina ma troppe buone scartate"). Il test esterno e le sessioni a cui punta ogni gruppo si riportano
accanto, non decidono.
Uso: python confronti_preregistrati.py --ris <cartella dei risultati di valuta_test.py> --out confronti_preregistrati.csv"""
import argparse
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--ris", required=True); ap.add_argument("--out", required=True)
a = ap.parse_args()
R = Path(a.ris)
ST = {n: pd.read_csv(R / f"stato_{n}.csv", dtype={"seed": str}) for n in ("interno", "esterno") if (R / f"stato_{n}.csv").exists()}
DT = {n: pd.read_csv(R / f"riconoscimento_{n}.csv", dtype={"seed": str}) for n in ("interno", "esterno") if (R / f"riconoscimento_{n}.csv").exists()}
CF = {n: pd.read_csv(R / f"confronti_{n}.csv") for n in ("interno", "esterno") if (R / f"confronti_{n}.csv").exists()}
INV = {"primo migliore": "secondo migliore", "secondo migliore": "primo migliore"}


def riga_conf(n, pezzo, x, y):
    c = CF[n]; c = c[c["pezzo"] == pezzo]
    r = c[(c["primo"] == x) & (c["secondo"] == y)]
    if len(r):
        r = r.iloc[0].to_dict(); return r
    r = c[(c["primo"] == y) & (c["secondo"] == x)]
    if not len(r):
        return None
    r = r.iloc[0].to_dict()
    sw = {"esito": INV.get(r["esito"], r["esito"])}
    for k1, k2 in (("buone_scartate_primo", "buone_scartate_secondo"), ("mcnemar_solo_primo_giusto", "mcnemar_solo_secondo_giusto")):
        if k1 in r:
            sw[k1], sw[k2] = r.get(k2), r.get(k1)
    r.update(sw); r["primo"], r["secondo"] = x, y
    return r


def media(n, liv, app, col):
    s = ST[n]; v = s[(s["livello"].astype(str) == liv) & (s["approccio"] == app) & (s["seed"] != "ins")][col]
    return round(float(v.mean()), 4) if len(v) and v.notna().any() else None


def errori(n, app):
    d = DT[n]; v = d[(d["approccio"] == app) & (d["seed"] != "ins")]["errori"]
    return round(float(v.mean()), 1) if len(v) else None


out = []


def aggiungi(domanda, pezzo, x, y, liv, braccio, principale=False, nota=""):
    for n in CF:
        r = riga_conf(n, pezzo, x, y)
        if r is None:
            out.append(dict(domanda=domanda, test=n, primo=x, secondo=y, esito="manca")); continue
        e = r["esito"]
        if braccio and n == "interno":
            bs = (r.get("buone_scartate_primo") or 0) - (r.get("buone_scartate_secondo") or 0)
            e = ("il primo aiuta" if bs <= 10 else "il primo domina ma troppe buone scartate") if e == "primo migliore" else \
                "il primo peggiora" if e == "secondo migliore" else e
        riga = dict(domanda=domanda, test=n, principale=principale, primo=x, secondo=y, misura=r["misura"], esito=e,
                    decide=(n == "interno"), nota=nota)
        if pezzo == "riconoscimento":
            riga.update(errori_medi_primo=errori(n, x), errori_medi_secondo=errori(n, y))
        else:
            riga.update(auc_media_primo=media(n, liv, x, "auc_media"), auc_media_secondo=media(n, liv, y, "auc_media"),
                        buone_scartate_primo=r.get("buone_scartate_primo"), buone_scartate_secondo=r.get("buone_scartate_secondo"),
                        rotte_perse_primo=media(n, liv, x, "rotte_perse"), rotte_perse_secondo=media(n, liv, y, "rotte_perse"),
                        vuote_perse_primo=media(n, liv, x, "vuote_perse"), vuote_perse_secondo=media(n, liv, y, "vuote_perse"),
                        mcnemar_solo_primo_giusto=r.get("mcnemar_solo_primo_giusto"), mcnemar_solo_secondo_giusto=r.get("mcnemar_solo_secondo_giusto"),
                        mcnemar_p=r.get("mcnemar_p"))
            for col in [c for c in ST[n].columns if c.startswith("auc_") and c != "auc_media"]:
                riga[f"{col}_primo"] = media(n, liv, x, col); riga[f"{col}_secondo"] = media(n, liv, y, col)
        out.append(riga)


aggiungi("D1", "riconoscimento", "R", "R-CN", None, False, True)
for liv in ("1", "2"):
    cl = ["C-YOLO[R]", "C-LR", "C-CNN0", "C-CNNp"]
    for i, x in enumerate(cl):
        for y in cl[i + 1:]:
            aggiungi("D2", f"stato, livello {liv}", x, y, liv, False, x == "C-YOLO[R]")
# catene K1 / K2: righe di stato di livelli diversi, si confrontano per dominanza qui (stessa regola)
for n in ST:
    s = ST[n]
    k1 = s[(s["livello"].astype(str) == "2") & (s["approccio"] == "C-YOLO[R]") & (s["seed"] != "ins")]["auc_media"].tolist()
    k2 = s[(s["livello"].astype(str) == "K2") & (s["approccio"] == "C-LR") & (s["seed"] != "ins")]["auc_media"].tolist()
    if k1 and k2:
        e = "primo migliore" if all(u > w for u in k1 for w in k2) else "secondo migliore" if all(w > u for u in k1 for w in k2) else "non distinguibile"
        out.append(dict(domanda="D2 catene", test=n, principale=True, primo="K1 (R-YOLO + C-YOLO)", secondo="K2 (R-CN + C-LR)",
                        misura="AUC media", esito=e, decide=(n == "interno"), auc_media_primo=round(sum(k1) / len(k1), 4),
                        auc_media_secondo=round(sum(k2) / len(k2), 4), nota="McNemar non calcolato: livelli diversi"))
P = "stato, livello 1"
for x, y, pr in (("R+COPIE", "R", False), ("R+FLUX", "R", True), ("R+CLASSICO", "R", True), ("R+FLUX", "R+CLASSICO", True)):
    aggiungi("D3", P, f"C-YOLO[{x}]", f"C-YOLO[{y}]", "1", True, pr)
if "interno" in ST:
    mf, mc = media("interno", "1", "C-YOLO[R+FLUX]", "auc_media"), media("interno", "1", "C-YOLO[R+CLASSICO]", "auc_media")
    if mf is not None and mc is not None:
        best = "R+FLUX" if mf >= mc else "R+CLASSICO"
        aggiungi("D3", P, "C-YOLO[R+FLUX+CLASSICO]", f"C-YOLO[{best}]", "1", True, True,
                 nota=f"il migliore dei due per media dei seed dell'AUC media del test interno ({mf} contro {mc})")
for x, y, pr in (("R+G4CL", "R+COPIE74", True), ("R+COPIE74", "R", False), ("R+G4CL", "R", False)):
    aggiungi("B (esplorativo)", P, f"C-YOLO[{x}]", f"C-YOLO[{y}]", "1", True, pr)
for x, y, pr in (("R+DF", "R+G4CLK", True), ("R+DF", "R+COPIE74", False)):
    aggiungi("DF (esplorativo)", P, f"C-YOLO[{x}]", f"C-YOLO[{y}]", "1", True, pr)
# riconoscimento dei bracci, solo riportato
for br in ("R+COPIE", "R+FLUX", "R+CLASSICO", "R+FLUX+CLASSICO", "R+G4CL", "R+COPIE74", "R+DF", "R+G4CLK"):
    aggiungi("riconoscimento dei bracci (riportato)", "riconoscimento", br, "R", None, False)
pd.DataFrame(out).to_csv(a.out, index=False)
print(f"{len(out)} confronti pre-registrati -> {a.out}")
