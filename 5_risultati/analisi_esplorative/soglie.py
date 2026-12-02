# Analisi esplorativa (23/11/2026): errori al variare della soglia sul punteggio di difetto, modelli allenati su R,
# livello 1, test interno ed esterno. Nessun riaddestramento: si rileggono le predizioni unite della modifica 13
# (stessa logica di valuta_test.py per p e per l'abbinamento dei riquadri di C-YOLO). Puramente descrittiva:
# una soglia scelta da queste curve e' scelta sul test, quindi ottimistica.
import gzip, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
import matplotlib; matplotlib.use("Agg"); import matplotlib.ticker; import matplotlib.pyplot as plt
R = Path("/mnt/user-data/outputs/seconda_fase/aggiunta13/risultati")
split = pd.read_csv("/mnt/attach/outputs/pezzi_test_fisso/split.csv"); SESS = dict(zip(split.foto, split.sessione))
STATI = ["buona", "rotta_tagliata", "vuota"]
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i; return i/u if u > 0 else 0
def abbina(v, p):
    if not v or not p: return {}
    I = np.array([[iou(x, y) for y in p] for x in v]); r, c = linear_sum_assignment(-I)
    return {i: j for i, j in zip(r, c) if I[i, j] >= .5}
T = np.round(np.arange(0, 1.0001, 0.01), 2)
MOD = ["C-YOLO", "C-CNNp", "C-LR", "C-CNN0"]
righe = []
for test in ("interno", "esterno"):
    D = json.load(gzip.open(R / f"predizioni_unite_{test}.json.gz"))
    veri = pd.DataFrame(D["veri"]); pf = {f: g.reset_index(drop=True) for f, g in veri.groupby("foto")}
    def da_box(bpf):
        out = {}
        for f, g in pf.items():
            bx = bpf.get(f, []); m = abbina(g[["x0","y0","x1","y1"]].values.tolist(), [b["xyxy"] for b in bx])
            for i, r in g.iterrows(): out[r.capsule_id] = bx[m[i]]["scores"] if i in m else None
        return out
    for mod in MOD:
        seeds = D["det"]["R"] if mod == "C-YOLO" else D["cls1"][mod]
        for s, x in seeds.items():
            if s not in ("0", "1", "2"): continue   # solo i 3 seed (l'insieme non entra)
            sc = da_box(x) if mod == "C-YOLO" else x
            st = veri.stato.values; S = [sc.get(c) for c in veri.capsule_id]
            trov = np.array([v is not None for v in S])
            P = np.array([((v[1]+v[2]) / max(sum(v), 1e-9)) if v is not None else np.nan for v in S])
            tipo = np.array([(np.argmax(v[1:]) + 1) if v is not None else -1 for v in S])
            vero = np.array([STATI.index(z) for z in st])
            for t in T:
                scart = trov & (P >= t)
                rp = int(((st == "rotta_tagliata") & ~scart).sum()); vp = int(((st == "vuota") & ~scart).sum())
                bs = int(((st == "buona") & scart).sum())
                sw = int((scart & (vero > 0) & (tipo != vero)).sum())
                righe.append(dict(test=test, modello=mod, seed=s, soglia=t, rotte_perse=rp, vuote_perse=vp, buone_scartate=bs,
                                  scambi=sw, errori_totali=rp + vp + bs))
A = pd.DataFrame(righe); A.to_csv("soglie_per_seed.csv", index=False)
M = A.groupby(["test", "modello", "soglia"]).mean(numeric_only=True).reset_index(); M.to_csv("soglie_medie.csv", index=False)
# riepilogo: errori a 0,5; soglia con meno errori totali; soglia piu' alta con rotte perse <= 5% (interno 13,85 su 277; esterno 4,4 su 88)
N = {"interno": 277, "esterno": 88}; rie = []
for (test, mod), g in M.groupby(["test", "modello"]):
    a = g[g.soglia == 0.5].iloc[0]; b = g.loc[g.errori_totali.idxmin()]; ok = g[g.rotte_perse <= 0.05 * N[test]]
    c = ok.loc[ok.soglia.idxmax()] if len(ok) else None
    rie.append(dict(test=test, modello=mod, err_05=a.errori_totali, rp_05=a.rotte_perse, bs_05=a.buone_scartate,
                    soglia_min_err=b.soglia, err_min=b.errori_totali, rp_min=b.rotte_perse, bs_min=b.buone_scartate,
                    soglia_rp5=None if c is None else c.soglia, bs_rp5=None if c is None else c.buone_scartate))
pd.DataFrame(rie).round(2).to_csv("soglie_riepilogo.csv", index=False)
# figura
COL = {"rotte_perse": "#2a78d6", "buone_scartate": "#eb6834", "vuote_perse": "#1baf7a", "scambi": "#eda100", "errori_totali": "#3d3d3a"}
NOMI = {"errori_totali": "errori totali", "rotte_perse": "rotte perse", "buone_scartate": "buone scartate", "vuote_perse": "vuote perse", "scambi": "scambi rotta-vuota"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
fig, ax = plt.subplots(2, 4, figsize=(13, 6.6), sharex=True)
for r, test in enumerate(("interno", "esterno")):
    for c, mod in enumerate(MOD):
        a = ax[r, c]; g = M[(M.test == test) & (M.modello == mod)]
        for k in NOMI:
            if test == "esterno" and k in ("vuote_perse", "scambi"): continue
            a.plot(g.soglia, g[k], color=COL[k], lw=2.4 if k == "errori_totali" else 1.8, label=NOMI[k])
        a.axvline(0.5, color="#8a8984", lw=1, ls="--"); a.grid(color="#e6e5e0", lw=0.6); a.set_axisbelow(True)
        for sp in ("top", "right"): a.spines[sp].set_visible(False)
        for sp in ("left", "bottom"): a.spines[sp].set_color("#b5b4ad")
        a.tick_params(colors="#5f5e5a")
        b = g.loc[g.errori_totali.idxmin()]; a.plot([b.soglia], [b.errori_totali], "o", ms=6, color="#3d3d3a", mec="white", mew=1.5)
        a.annotate(f"min {b.errori_totali:.0f} a {b.soglia:.2f}".replace(".", ","), (b.soglia, b.errori_totali), xytext=((-6 if b.soglia > 0.4 else 6), 16), textcoords="offset points", ha=("right" if b.soglia > 0.4 else "left"), fontsize=8, color="#3d3d3a", bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        if r == 0: a.set_title(mod, fontsize=11, fontweight="bold", color="#1f1e1c", loc="left")
        if c == 0: a.set_ylabel(f"test {test}\ncapsule (media dei seed)", color="#5f5e5a")
        if r == 1: a.set_xlabel("soglia sul punteggio di difetto p", color="#5f5e5a")
        a.set_xlim(0, 1)
        a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
h, l = ax[0, 0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, frameon=False, bbox_to_anchor=(0.5, 0.935), fontsize=9.5)
fig.suptitle("Errori al variare della soglia, modelli allenati su R (livello 1)", x=0.012, y=0.995, ha="left", fontsize=13, fontweight="bold", color="#1f1e1c")
fig.text(0.012, 0.952, "Test interno: 277 rotte, 112 vuote, 430 buone. Test esterno: 88 rotte, 86 buone, nessuna vuota. Linea tratteggiata = soglia 0,5 usata nei risultati.", fontsize=9, color="#5f5e5a")
fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig("figura_errori_soglia.png", dpi=220, facecolor="white"); print("ok")
