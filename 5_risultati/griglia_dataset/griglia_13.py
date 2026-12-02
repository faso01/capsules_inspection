# -*- coding: utf-8 -*-
"""Modifica 13: griglia 4 modelli x 9 dataset dalle uscite di valuta_test.py (invariato) sulle predizioni unite
(prima fase + modifica 12 + modifica 13). Stesse misure e stessa logica di griglia_sf.py. In piu' i confronti fissati
dalla modifica 13: R+DF contro R+G4CLK, R+FLUX contro R+COPIE, R+CLASSICO contro R+COPIE (e R+FLUX contro R+CLASSICO
come nella modifica 12). Non calcola misure nuove.
Uso: python griglia_13.py --ris <risultati di valuta_test.py> --out griglia"""
import argparse
from pathlib import Path
import pandas as pd

ap = argparse.ArgumentParser(); ap.add_argument("--ris", required=True); ap.add_argument("--out", required=True); a = ap.parse_args()
R, OUT = Path(a.ris), Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
DS = ["R", "R+COPIE", "R+FLUX", "R+CLASSICO", "R+FLUX+CLASSICO", "R+DF", "R+G4CLK", "R+G4CL", "R+FLUX+CLASSICO+DF"]
MOD = ["C-YOLO", "C-CNNp", "C-LR", "C-CNN0"]
COPPIE = [("R+DF", "R+G4CLK"), ("R+FLUX", "R+COPIE"), ("R+CLASSICO", "R+COPIE"), ("R+FLUX", "R+CLASSICO")]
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
        for x, y in COPPIE:
            e, p, a1, a2 = esito(C, nome(m, x), nome(m, y))
            righe.append(dict(modello=m, dataset=f"{x} contro {y}",
                              contro_R={"primo migliore": f"{x} meglio", "secondo migliore": f"{y} meglio"}.get(e, e),
                              mcnemar_p=p, solo_questo_giusto=a1, solo_R_giusto=a2))
    T = pd.DataFrame(righe); T.to_csv(OUT / f"griglia13_{test}.csv", index=False)
    piv = T[T["dataset"].isin(DS)].pivot(index="modello", columns="dataset", values="auc_media").reindex(index=MOD, columns=DS)
    print(f"\n== {test}: AUC media (media dei 3 seed)\n" + piv.to_string())
    piv2 = T[T["dataset"].isin(DS[1:])].pivot(index="modello", columns="dataset", values="contro_R").reindex(index=MOD, columns=DS[1:])
    print(f"-- {test}: esito contro R dello stesso modello\n" + piv2.to_string())
    print(T[T["dataset"].str.contains(" contro ")][["modello", "dataset", "contro_R", "mcnemar_p", "solo_questo_giusto", "solo_R_giusto"]].to_string(index=False))
