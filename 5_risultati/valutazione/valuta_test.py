# -*- coding: utf-8 -*-
"""Valutazione unica del test fisso (protocollo, sezione 6), dalle predizioni di predici_test.py. Scritta il 5/11/2026,
prima di qualsiasi valutazione sul test; la sua impronta si registra prima di lanciarla.
Riconoscimento: abbinamento ungherese con IoU >= 0,5; errori = capsule non trovate + riquadri in piu' (misura
  principale); foto con conteggio esatto, IoU mediana.
Stato: punteggio di difetto p = (rotta + vuota) / somma; AUC buone contro difettose dentro ogni sessione, media delle
  sessioni (misura principale); a p >= 0,5: rotte perse, vuote perse, buone scartate; decisione a tre vie (0,1-0,9);
  scambi rotta/vuota; 15/10 per luce (prime 4 foto calda, 7 neutra, ultime 11 fredda).
  Livello 1 = riquadri veri (per C-YOLO i suoi riquadri abbinati ai veri; le capsule non trovate si contano a parte).
  Livello 2 = riquadri dell'insieme R-YOLO. Catene: K1 (R-YOLO + classe YOLO), K2 (R-CN + C-LR), su ogni capsula vera:
  non trovata = errore (una difettosa non trovata e' persa).
Regola di dominanza dei seed: X meglio di Y se tutti i seed di X battono tutti i seed di Y (con un seed solo: batte o e'
  battuto da tutti); altrimenti "non distinguibile". Accanto: McNemar esatto sulle decisioni degli insiemi a 0,5.
Bracci: anche buone scartate (media dei seed) non piu' di 10 sopra il termine di confronto.
Uso: python valuta_test.py --pred predizioni_interno.json [--pred-esterno predizioni_esterno.json] --out risultati"""
import argparse, json, math
from itertools import combinations
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from scipy.stats import binomtest
from sklearn.metrics import roc_auc_score

Q = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument("--pred", required=True); ap.add_argument("--pred-esterno", default=""); ap.add_argument("--out", required=True)
a = ap.parse_args()
OUT = Path(a.out); OUT.mkdir(parents=True, exist_ok=True)
split = pd.read_csv(Q / "split.csv"); SESS = dict(zip(split["foto"], split["sessione"]))
STATI = ["buona", "rotta_tagliata", "vuota"]


def iou(a, b):
    ix = max(0.0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    i = ix * iy; u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - i
    return i / u if u > 0 else 0.0


def abbina(veri, pred):
    """-> {indice vero: indice predetto} con IoU >= 0,5, e lista delle IoU"""
    if not veri or not pred:
        return {}, []
    I = np.array([[iou(v, p) for p in pred] for v in veri]); r, c = linear_sum_assignment(-I)
    m = {i: j for i, j in zip(r, c) if I[i, j] >= 0.5}
    return m, [I[i, j] for i, j in m.items()]


def luce(foto):
    if SESS.get(foto) != "bianco_20261015":
        return ""
    ordine = sorted(f for f in SESS if SESS[f] == "bianco_20261015"); k = ordine.index(foto)
    return "calda" if k < 4 else "neutra" if k < 11 else "fredda"


def p_dif(s):
    s = np.asarray(s, float); return float((s[1] + s[2]) / max(s.sum(), 1e-9))


def valuta(D, nome):
    veri = pd.DataFrame(D["veri"]); veri["sessione"] = veri["foto"].map(lambda f: SESS.get(f, "20261030_esterno"))
    veri["luce"] = veri["foto"].map(luce); veri["dif"] = veri["stato"] != "buona"
    perfoto = {f: g.reset_index(drop=True) for f, g in veri.groupby("foto")}
    righe_det, righe_cls, punteggi = [], [], {}

    # ---------- riconoscimento ----------
    for app, seeds in D["det"].items():
        for s, pf in seeds.items():
            nt = ip = esatte = 0; ious = []; persess = {}
            for f, g in perfoto.items():
                pred = [b["xyxy"] for b in pf.get(f, [])]
                m, io = abbina(g[["x0", "y0", "x1", "y1"]].values.tolist(), pred)
                n_nt, n_ip = len(g) - len(m), len(pred) - len(m)
                nt += n_nt; ip += n_ip; esatte += len(pred) == len(g); ious += io
                ss = persess.setdefault(g["sessione"].iloc[0], [0, 0]); ss[0] += n_nt; ss[1] += n_ip
            righe_det.append(dict(approccio=app, seed=s, errori=nt + ip, non_trovate=nt, in_piu=ip, foto_esatte=esatte,
                                  foto=len(perfoto), iou_mediana=round(float(np.median(ious)), 3) if ious else None,
                                  per_sessione="; ".join(f"{k}: {v[0]}+{v[1]}" for k, v in sorted(persess.items()))))

    # ---------- stato: punteggi per capsula vera ----------
    def da_riquadri(boxes_pf, chiave_p):
        """p per ogni capsula vera dai riquadri abbinati; NaN se non trovata"""
        out = {}
        for f, g in perfoto.items():
            bx = boxes_pf.get(f, []); m, _ = abbina(g[["x0", "y0", "x1", "y1"]].values.tolist(), [b["xyxy"] for b in bx])
            for i, r in g.iterrows():
                out[r["capsule_id"]] = (chiave_p(bx[m[i]]) if i in m else None)
        return out

    for app, seeds in D["det"].items():                       # C-YOLO dei bracci (livello 1: suoi riquadri)
        if app == "R-CN":
            continue
        for s, pf in seeds.items():
            punteggi[("1", f"C-YOLO[{app}]", s)] = da_riquadri(pf, lambda b: (p_dif(b["scores"]), b["scores"]))
    for app, seeds in D["cls1"].items():                      # classificatori sui riquadri veri
        for s, pc in seeds.items():
            punteggi[("1", app, s)] = {c: (p_dif(v), v) for c, v in pc.items()}
        if len(seeds) == 3:                                   # insieme = media delle probabilita'
            punteggi[("1", app, "ins")] = {c: (p_dif(np.mean([seeds[s][c] for s in seeds], 0)), list(np.mean([seeds[s][c] for s in seeds], 0)))
                                           for c in next(iter(seeds.values()))}
    for chiave, liv in (("cls2", "2"), ("cls2cn", "K2")):
        for app, seeds in D.get(chiave, {}).items():
            for s, pf in seeds.items():
                punteggi[(liv, app, s)] = da_riquadri({f: [dict(xyxy=b["xyxy"], scores=b["p"]) for b in v] for f, v in pf.items()},
                                                      lambda b: (p_dif(b["scores"]), b["scores"]))
            if len(seeds) == 3:
                ins = {}
                for f in next(iter(seeds.values())):
                    ins[f] = [dict(xyxy=seeds["0"][f][k]["xyxy"], scores=list(np.mean([seeds[s][f][k]["p"] for s in seeds], 0)))
                              for k in range(len(seeds["0"][f]))]
                punteggi[(liv, app, "ins")] = da_riquadri(ins, lambda b: (p_dif(b["scores"]), b["scores"]))
    if "R" in D["det"]:                                       # C-YOLO a livello 2 e catena K1 = insieme R-YOLO
        for s, pf in D["det"]["R"].items():
            punteggi[("2", "C-YOLO[R]", s)] = punteggi[("1", "C-YOLO[R]", s)]

    for (liv, app, s), P in punteggi.items():
        v = veri.copy(); v["p"] = v["capsule_id"].map(lambda c: P.get(c, (None,))[0] if P.get(c) else None)
        v["sc"] = v["capsule_id"].map(lambda c: P[c][1] if P.get(c) else None)
        trov = v[v["p"].notna()]
        aucs = {}
        for se, g in trov.groupby("sessione"):
            if g["dif"].nunique() == 2:
                aucs[se] = roc_auc_score(g["dif"], g["p"])
        persa = lambda st: int(((v["stato"] == st) & ((v["p"] < 0.5) | v["p"].isna())).sum())
        dif = trov[trov["dif"] & (trov["p"] >= 0.5)]
        scambi = int(sum((np.argmax(sc[1:]) + 1) != STATI.index(st) for sc, st in zip(dif["sc"], dif["stato"])))
        tre = lambda st, lo, hi: int(((trov["stato"] == st) & (trov["p"] > lo) & (trov["p"] < hi)).sum())
        r = dict(livello=liv, approccio=app, seed=s, auc_media=round(float(np.mean(list(aucs.values()))), 4) if aucs else None,
                 non_trovate=int(v["p"].isna().sum()), rotte_perse=persa("rotta_tagliata"), vuote_perse=persa("vuota"),
                 buone_scartate=int(((trov["stato"] == "buona") & (trov["p"] >= 0.5)).sum()), scambi_rotta_vuota=scambi,
                 a_persona=int(((trov["p"] > 0.1) & (trov["p"] < 0.9)).sum()),
                 difettose_buone_tre_vie=int((trov["dif"] & (trov["p"] <= 0.1)).sum()) + int((v["dif"] & v["p"].isna()).sum()),
                 buone_scartate_tre_vie=int(((trov["stato"] == "buona") & (trov["p"] >= 0.9)).sum()))
        for se, x in sorted(aucs.items()):
            r[f"auc_{se}"] = round(float(x), 4)
        for lu in ("calda", "neutra", "fredda"):
            g = v[v["luce"] == lu]
            if len(g):
                r[f"15-10_{lu}_rotte_perse"] = int((g["dif"] & ((g["p"] < 0.5) | g["p"].isna())).sum())
                r[f"15-10_{lu}_buone_scartate"] = int(((g["stato"] == "buona") & (g["p"] >= 0.5)).sum())
        righe_cls.append(r)

    det = pd.DataFrame(righe_det); cls = pd.DataFrame(righe_cls)
    det.to_csv(OUT / f"riconoscimento_{nome}.csv", index=False); cls.to_csv(OUT / f"stato_{nome}.csv", index=False)

    # ---------- confronti ----------
    def dominanza(x, y, col, meglio_alto):
        sx = x[x["seed"] != "ins"][col].dropna().tolist(); sy = y[y["seed"] != "ins"][col].dropna().tolist()
        if not sx or not sy:
            return "manca"
        b = (lambda u, w: u > w) if meglio_alto else (lambda u, w: u < w)
        if all(b(u, w) for u in sx for w in sy):
            return "primo migliore"
        if all(b(w, u) for u in sx for w in sy):
            return "secondo migliore"
        return "non distinguibile"

    def mcnemar(px, py):
        cx = {c: (p is not None and p >= 0.5) for c, p in px.items()}; cy = {c: (p is not None and p >= 0.5) for c, p in py.items()}
        vero = dict(zip(veri["capsule_id"], veri["dif"]))
        okx = {c: cx[c] == vero[c] for c in cx if c in cy}; oky = {c: cy[c] == vero[c] for c in okx}
        n01 = sum(okx[c] and not oky[c] for c in okx); n10 = sum(oky[c] and not okx[c] for c in okx)
        return n01, n10, (binomtest(n01, n01 + n10).pvalue if n01 + n10 else 1.0)

    conf = []
    for x, y in combinations(sorted(det["approccio"].unique()), 2):
        conf.append(dict(pezzo="riconoscimento", primo=x, secondo=y, misura="errori",
                         esito=dominanza(det[det.approccio == x], det[det.approccio == y], "errori", False)))
    for liv in sorted(cls["livello"].unique()):
        c = cls[cls["livello"] == liv]
        for x, y in combinations(sorted(c["approccio"].unique()), 2):
            ex = dominanza(c[c.approccio == x], c[c.approccio == y], "auc_media", True)
            px = {k: v[0] if v else None for k, v in punteggi.get((liv, x, "ins"), punteggi.get((liv, x, "0"), {})).items()}
            py = {k: v[0] if v else None for k, v in punteggi.get((liv, y, "ins"), punteggi.get((liv, y, "0"), {})).items()}
            n01, n10, pv = mcnemar(px, py) if px and py else (None, None, None)
            bx = c[(c.approccio == x) & (c.seed != "ins")]["buone_scartate"].mean(); by = c[(c.approccio == y) & (c.seed != "ins")]["buone_scartate"].mean()
            conf.append(dict(pezzo=f"stato, livello {liv}", primo=x, secondo=y, misura="AUC media", esito=ex,
                             buone_scartate_primo=round(bx, 1), buone_scartate_secondo=round(by, 1),
                             mcnemar_solo_primo_giusto=n01, mcnemar_solo_secondo_giusto=n10, mcnemar_p=None if pv is None else round(pv, 4)))
    pd.DataFrame(conf).to_csv(OUT / f"confronti_{nome}.csv", index=False)
    print(f"{nome}: {len(det)} righe di riconoscimento, {len(cls)} di stato, {len(conf)} confronti -> {OUT}")


valuta(json.loads(Path(a.pred).read_text()), "interno")
if a.pred_esterno:
    valuta(json.loads(Path(a.pred_esterno).read_text()), "esterno")
