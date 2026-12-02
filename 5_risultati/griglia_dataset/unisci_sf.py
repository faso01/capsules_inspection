# -*- coding: utf-8 -*-
"""Seconda fase (modifica 12): unisce alle predizioni della prima fase (predizioni_<insieme>.json del 13/11, invariate)
le predizioni nuove, con nomi che dicono modello e dataset, cosi' valuta_test.py (invariato) calcola tutte le caselle
con lo stesso codice della prima fase:
  det["R+FLUX+CLASSICO+DF"]          -> C-YOLO[R+FLUX+CLASSICO+DF]
  cls1["C-LR"] di un dataset D       -> cls1["C-LR[D]"]   (lo stesso per C-CNN0 e C-CNNp; C-CNNp[R-gpu] = controllo)
Nessun livello 2 nella seconda fase (cls2 resta quello della prima fase).
Uso: python unisci_sf.py --prima predizioni_interno.json --nuove pred_D1.json:D1 pred_D2.json:D2 ... --out unite.json"""
import argparse, json

ap = argparse.ArgumentParser(); ap.add_argument("--prima", required=True); ap.add_argument("--nuove", nargs="+", required=True)
ap.add_argument("--out", required=True); a = ap.parse_args()
U = json.load(open(a.prima))
for voce in a.nuove:
    f, ds = voce.rsplit(":", 1); N = json.load(open(f))
    assert N["insieme"] == U["insieme"] and N["foto"] == U["foto"], f"{f}: insieme o foto diversi dalla prima fase"
    assert sorted(r["capsule_id"] for r in N["veri"]) == sorted(r["capsule_id"] for r in U["veri"]), f"{f}: capsule diverse"
    for br, v in N["det"].items():
        if br in U["det"]:
            continue                      # bracci gia' valutati nella prima fase: si tengono quelli
        U["det"][br] = v
    for app, v in N["cls1"].items():
        nome = f"{app}[{ds}]"; assert nome not in U["cls1"], nome
        U["cls1"][nome] = v
json.dump(U, open(a.out, "w"))
print("unite:", len(U["det"]), "bracci YOLO,", len(U["cls1"]), "classificatori ->", a.out)
