# -*- coding: utf-8 -*-
"""Seconda fase (modifica 12): la tabella 4 modelli x 6 dataset dalle uscite di valuta_test.py (stato_*.csv, confronti_*.csv)
calcolate sulle predizioni unite. Livello 1. Per ogni casella: AUC media (media dei 3 seed e i 3 seed), buone scartate,
rotte perse e vuote perse a 0,5 (media dei seed), esito della regola dei seed contro R dello stesso modello, McNemar.
In piu': R+FLUX contro R+CLASSICO per ogni modello. Non calcola misure nuove.
Uso: python griglia_sf.py --ris <risultati di valuta_test.py> --out griglia"""
import argparse
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--ris", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
R, OUT = Path(a.ris), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
DS = ["R", "R+FLUX", "R+CLASSICO", "R+DF", "R+FLUX+CLASSICO", "R+FLUX+CLASSICO+DF"]
MOD = ["C-YOLO", "C-CNNp", "C-LR", "C-CNN0"]
INV = {"primo migliore": "secondo migliore", "secondo migliore": "primo migliore"}


def nome(m, d):
    if m == "C-YOLO":
        return f"C-YOLO[{d}]"
    return m if d == "R" else f"{m}[{d}]"


def esito(C, x, y):
    c = C[C["pezzo"] == "stato, livello 1"]
    r = c[(c["primo"] == x) & (c["secondo"] == y)]
    if len(r):
        r = r.iloc[0]; return r["esito"], r.get("mcnemar_p"), r.get("mcnemar_solo_primo_giusto"), r.get("mcnemar_solo_secondo_giusto")
    r = c[(c["primo"] == y) & (c["secondo"] == x)]
    if len(r):
        r = r.iloc[0]; return INV.get(r["esito"], r["esito"]), r.get("mcnemar_p"), r.get("mcnemar_solo_secondo_giusto"), r.get("mcnemar_solo_primo_giusto")
    return "manca", None, None, None


for test in ("interno", "esterno"):
    S = pd.read_csv(R / f"stato_{test}.csv", dtype={"seed": str}); S = S[S["livello"].astype(str) == "1"]
    C = pd.read_csv(R / f"confronti_{test}.csv")
    righe = []
    for m in MOD:
        for d in DS:
            n = nome(m, d); g = S[(S["approccio"] == n) & (S["seed"] != "ins")]
            if g.empty:
                righe.append(dict(modello=m, dataset=d, approccio=n, stato="manca")); continue
            r = dict(modello=m, dataset=d, approccio=n, seed_n=len(g), auc_media=round(g["auc_media"].mean(), 4),
                     auc_seed=" / ".join(f"{v:.3f}" for v in g.sort_values("seed")["auc_media"]),
                     buone_scartate=round(g["buone_scartate"].mean(), 1), rotte_perse=round(g["rotte_perse"].mean(), 1),
                     vuote_perse=round(g["vuote_perse"].mean(), 1))
            for col in [c for c in S.columns if c.startswith("auc_") and c != "auc_media"]:
                r[col] = round(g[col].mean(), 4) if g[col].notna().any() else None
            if d != "R":
                e, p, a1, a2 = esito(C, n, nome(m, "R"))
                r.update(contro_R={"primo migliore": "meglio di R", "secondo migliore": "peggio di R"}.get(e, e),
                         mcnemar_p=p, solo_questo_giusto=a1, solo_R_giusto=a2)
            righe.append(r)
        e, p, a1, a2 = esito(C, nome(m, "R+FLUX"), nome(m, "R+CLASSICO"))
        righe.append(dict(modello=m, dataset="R+FLUX contro R+CLASSICO", contro_R={"primo migliore": "FLUX meglio", "secondo migliore": "CLASSICO meglio"}.get(e, e),
                          mcnemar_p=p, solo_questo_giusto=a1, solo_R_giusto=a2))
    T = pd.DataFrame(righe); T.to_csv(OUT / f"griglia_{test}.csv", index=False)
    piv = T[T["dataset"].isin(DS)].pivot(index="modello", columns="dataset", values="auc_media").reindex(index=MOD, columns=DS)
    print(f"\n== {test}: AUC media (media dei 3 seed)\n" + piv.to_string())
    piv2 = T[T["dataset"].isin(DS[1:])].pivot(index="modello", columns="dataset", values="contro_R").reindex(index=MOD, columns=DS[1:])
    print(f"-- {test}: esito contro R dello stesso modello\n" + piv2.to_string())
    print(T[T["dataset"] == "R+FLUX contro R+CLASSICO"][["modello", "contro_R", "mcnemar_p"]].to_string(index=False))
