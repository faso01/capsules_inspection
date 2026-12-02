# Analisi esplorativa per il capitolo 5 (22/11/2026). Non tocca nulla del congelato: rilegge le predizioni unite
# della seconda fase e ricostruisce i punteggi per capsula con la stessa logica di valuta_test.py.
# Misure in piu' (descrittive, decise prima di guardarle): rotte perse per sessione e per causa (non trovata / p<0,5),
# mediane del punteggio per stato, AUC su tutto il test (non per sessione), buone scartate a richiamo delle rotte 95%
# (soglia scelta sul test stesso: ottimistica, solo descrittiva).
import gzip, json, sys
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
from sklearn.metrics import roc_auc_score
R = Path("/mnt/user-data/outputs/seconda_fase/risultati")
split = pd.read_csv("/mnt/attach/outputs/pezzi_test_fisso/split.csv"); SESS = dict(zip(split.foto, split.sessione))
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i; return i/u if u > 0 else 0
def abbina(v, p):
    if not v or not p: return {}
    I = np.array([[iou(x, y) for y in p] for x in v]); r, c = linear_sum_assignment(-I)
    return {i: j for i, j in zip(r, c) if I[i, j] >= .5}
pdif = lambda s: float((s[1]+s[2]) / max(sum(s), 1e-9))
righe = []
for nome in ("interno", "esterno"):
    D = json.load(gzip.open(R / f"predizioni_unite_{nome}.json.gz"))
    veri = pd.DataFrame(D["veri"]); veri["sessione"] = veri.foto.map(lambda f: SESS.get(f, "esterno_" + ("gialle" if "giall" in f else "verdi")))
    pf = {f: g.reset_index(drop=True) for f, g in veri.groupby("foto")}
    def da_box(bpf):
        out = {}
        for f, g in pf.items():
            bx = bpf.get(f, []); m = abbina(g[["x0","y0","x1","y1"]].values.tolist(), [b["xyxy"] for b in bx])
            for i, r in g.iterrows(): out[r.capsule_id] = pdif(bx[m[i]]["scores"]) if i in m else np.nan
        return out
    P = {}
    for app, seeds in D["det"].items():
        if app == "R-CN": continue
        for s, x in seeds.items(): P[("1", f"C-YOLO[{app}]", s)] = da_box(x)
    for app, seeds in D["cls1"].items():
        for s, x in seeds.items(): P[("1", app, s)] = {c: pdif(v) for c, v in x.items()}
    for k, liv in (("cls2", "2"), ("cls2cn", "K2")):
        for app, seeds in D[k].items():
            for s, x in seeds.items(): P[(liv, app, s)] = da_box({f: [dict(xyxy=b["xyxy"], scores=b["p"]) for b in v] for f, v in x.items()})
    for (liv, app, s), sc in P.items():
        v = veri.copy(); v["p"] = v.capsule_id.map(sc); v["dif"] = v.stato != "buona"
        ro = v[v.stato == "rotta_tagliata"]; bu = v[v.stato == "buona"]; vu = v[v.stato == "vuota"]; t = v.dropna(subset=["p"])
        r = dict(test=nome, livello=liv, approccio=app, seed=s, n_rotte=len(ro), n_buone=len(bu), n_vuote=len(vu),
                 rotte_non_trovate=int(ro.p.isna().sum()), rotte_p_sotto=int((ro.p < .5).sum()),
                 vuote_perse=int(((vu.p < .5) | vu.p.isna()).sum()), buone_scartate=int((bu.p >= .5).sum()),
                 buone_non_trovate=int(bu.p.isna().sum()),
                 med_p_buone=bu.p.median(), med_p_rotte=ro.p.median(), med_p_vuote=vu.p.median() if len(vu) else np.nan,
                 auc_globale=roc_auc_score(t.dif, t.p))
        r["rotte_perse"] = r["rotte_non_trovate"] + r["rotte_p_sotto"]
        for se, g in ro.groupby("sessione"): r[f"rp_{se}"] = int(((g.p < .5) | g.p.isna()).sum())
        for se, g in bu.groupby("sessione"): r[f"bs_{se}"] = int((g.p >= .5).sum())
        pr = ro.p.fillna(-1).values; thr = np.quantile(pr, .05)          # 95% delle rotte sopra la soglia
        r["soglia_r95"] = thr; r["buone_scartate_r95"] = int((bu.p >= thr).sum())
        righe.append(r)
T = pd.DataFrame(righe); T.to_csv("analisi_cap5_per_seed.csv", index=False)
M = T[T.seed.isin(["0","1","2"])].groupby(["test","livello","approccio"]).mean(numeric_only=True).round(3)
M.to_csv("analisi_cap5_medie.csv"); print(M.shape)

# --- aggiunta: buone con p >= 0,9 per sessione (modelli su R, test interno)
D = json.load(gzip.open(R / "predizioni_unite_interno.json.gz"))
veri = pd.DataFrame(D["veri"]); veri["sessione"] = veri.foto.map(SESS)
pf = {f: g.reset_index(drop=True) for f, g in veri.groupby("foto")}
out = []
for s in ("0", "1", "2"):
    sc = {}
    for f, g in pf.items():
        bx = D["det"]["R"][s].get(f, []); m = abbina(g[["x0","y0","x1","y1"]].values.tolist(), [b["xyxy"] for b in bx])
        for i, r in g.iterrows(): sc[r.capsule_id] = pdif(bx[m[i]]["scores"]) if i in m else np.nan
    for nome, P in (("C-YOLO", sc), ("C-CNNp", {c: pdif(v) for c, v in D["cls1"]["C-CNNp"][s].items()})):
        v = veri[veri.stato == "buona"].copy(); v["p"] = v.capsule_id.map(P)
        for se, g in v.groupby("sessione"): out.append(dict(modello=nome, seed=s, sessione=se, buone_p09=int((g.p >= .9).sum())))
B = pd.DataFrame(out).groupby(["modello", "sessione"]).buone_p09.mean().round(1); B.to_csv("buone_sicure_per_sessione.csv"); print(B)
