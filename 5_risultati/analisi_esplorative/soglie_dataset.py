# Analisi esplorativa (23/11/2026): per ogni dataset, i 4 modelli a confronto al variare della soglia su p.
# Stessa logica di soglie.py (e di valuta_test.py); predizioni unite della modifica 13; solo i 3 seed, media.
# Descrittiva: nessun test statistico per soglia; una soglia letta da queste curve e' scelta sul test.
import gzip, json
from pathlib import Path
import numpy as np, pandas as pd
from scipy.optimize import linear_sum_assignment
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.ticker
R = Path("/mnt/user-data/outputs/seconda_fase/aggiunta13/risultati")
STATI = ["buona", "rotta_tagliata", "vuota"]
DS = ["R", "R+COPIE", "R+FLUX", "R+CLASSICO", "R+FLUX+CLASSICO", "R+DF", "R+G4CLK", "R+G4CL", "R+FLUX+CLASSICO+DF"]
MOD = ["C-YOLO", "C-CNNp", "C-LR", "C-CNN0"]
T = np.round(np.arange(0, 1.0001, 0.01), 2)
def iou(a, b):
    ix = max(0, min(a[2], b[2]) - max(a[0], b[0])); iy = max(0, min(a[3], b[3]) - max(a[1], b[1])); i = ix * iy
    u = (a[2]-a[0])*(a[3]-a[1]) + (b[2]-b[0])*(b[3]-b[1]) - i; return i/u if u > 0 else 0
def abbina(v, p):
    if not v or not p: return {}
    I = np.array([[iou(x, y) for y in p] for x in v]); r, c = linear_sum_assignment(-I)
    return {i: j for i, j in zip(r, c) if I[i, j] >= .5}
righe = []
for test in ("interno", "esterno"):
    D = json.load(gzip.open(R / f"predizioni_unite_{test}.json.gz"))
    veri = pd.DataFrame(D["veri"]); pf = {f: g.reset_index(drop=True) for f, g in veri.groupby("foto")}
    st = veri.stato.values; vero = np.array([STATI.index(z) for z in st])
    def da_box(bpf):
        out = {}
        for f, g in pf.items():
            bx = bpf.get(f, []); m = abbina(g[["x0","y0","x1","y1"]].values.tolist(), [b["xyxy"] for b in bx])
            for i, r in g.iterrows(): out[r.capsule_id] = bx[m[i]]["scores"] if i in m else None
        return out
    for ds in DS:
        for mod in MOD:
            if mod == "C-YOLO": seeds, box = D["det"][ds], True
            else: seeds, box = D["cls1"][mod if ds == "R" else f"{mod}[{ds}]"], False
            for s, x in seeds.items():
                if s not in ("0", "1", "2"): continue
                sc = da_box(x) if box else x; S = [sc.get(c) for c in veri.capsule_id]
                trov = np.array([v is not None for v in S])
                P = np.array([((v[1]+v[2]) / max(sum(v), 1e-9)) if v is not None else np.nan for v in S])
                tipo = np.array([(np.argmax(v[1:]) + 1) if v is not None else -1 for v in S])
                for t in T:
                    sc_ = trov & (P >= t)
                    rp = int(((st == "rotta_tagliata") & ~sc_).sum()); vp = int(((st == "vuota") & ~sc_).sum())
                    bs = int(((st == "buona") & sc_).sum()); sw = int((sc_ & (vero > 0) & (tipo != vero)).sum())
                    righe.append(dict(test=test, dataset=ds, modello=mod, seed=s, soglia=t, rotte_perse=rp, vuote_perse=vp,
                                      difettose_perse=rp + vp, buone_scartate=bs, scambi=sw, errori_totali=rp + vp + bs))
A = pd.DataFrame(righe); M = A.groupby(["test", "dataset", "modello", "soglia"]).mean(numeric_only=True).reset_index()
M.to_csv("soglie_dataset_medie.csv", index=False)
# controllo: a 0,5 deve coincidere con la griglia
G = pd.concat([pd.read_csv(R / f"griglia13_{t}.csv").assign(test=t) for t in ("interno", "esterno")]).dropna(subset=["auc_media"])
chk = M[M.soglia == 0.5].merge(G[["test", "modello", "dataset", "rotte_perse", "buone_scartate"]], on=["test", "modello", "dataset"], suffixes=("", "_g"))
print("max diff rotte", (chk.rotte_perse - chk.rotte_perse_g).abs().max(), "buone", (chk.buone_scartate - chk.buone_scartate_g).abs().max(), len(chk))
COL = {"C-YOLO": "#2a78d6", "C-CNNp": "#eb6834", "C-LR": "#1baf7a", "C-CNN0": "#eda100"}
MIS = [("difettose_perse", "difettose perse (rotte + vuote)"), ("buone_scartate", "buone scartate"), ("scambi", "scambi rotta-vuota"), ("errori_totali", "errori totali")]
NTOT = {"interno": "277 rotte, 112 vuote, 430 buone", "esterno": "88 rotte, 86 buone, nessuna vuota"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
for k, ds in enumerate(DS, 1):
    fig, ax = plt.subplots(2, 4, figsize=(14, 6.6), sharex=True)
    for r, test in enumerate(("interno", "esterno")):
        for c, (col, tit) in enumerate(MIS):
            a = ax[r, c]
            if test == "esterno" and col == "scambi":
                a.axis("off"); a.text(0.5, 0.5, "non applicabile:\nnessuna vuota nel test esterno", ha="center", va="center", color="#8a8984", transform=a.transAxes); continue
            for mod in MOD:
                g = M[(M.test == test) & (M.dataset == ds) & (M.modello == mod)]
                a.plot(g.soglia, g[col], color=COL[mod], lw=2, label=mod)
            a.axvline(0.5, color="#8a8984", lw=1, ls="--"); a.grid(color="#e6e5e0", lw=0.6); a.set_axisbelow(True); a.set_xlim(0, 1)
            for sp in ("top", "right"): a.spines[sp].set_visible(False)
            for sp in ("left", "bottom"): a.spines[sp].set_color("#b5b4ad")
            a.tick_params(colors="#5f5e5a"); a.xaxis.set_major_formatter(matplotlib.ticker.FuncFormatter(lambda v, _: f"{v:.1f}".replace(".", ",")))
            if r == 0: a.set_title(tit, fontsize=10.5, fontweight="bold", color="#1f1e1c", loc="left")
            if c == 0: a.set_ylabel(f"test {test}\ncapsule (media dei seed)", color="#5f5e5a")
            if r == 1: a.set_xlabel("soglia sul punteggio di difetto p", color="#5f5e5a")
    h, l = ax[0, 0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=4, frameon=False, bbox_to_anchor=(0.5, 0.935), fontsize=10)
    fig.suptitle(f"Figura {k}/9 · dataset {ds}: i quattro modelli al variare della soglia (livello 1)", x=0.01, y=0.995, ha="left", fontsize=13, fontweight="bold", color="#1f1e1c")
    fig.text(0.01, 0.952, f"Test interno: {NTOT['interno']}. Test esterno: {NTOT['esterno']}. Linea tratteggiata = soglia 0,5 usata nei risultati. C-LR: una corsa; gli altri: media di 3 seed.", fontsize=9, color="#5f5e5a")
    fig.tight_layout(rect=(0, 0, 1, 0.9)); fig.savefig(f"soglia_{k:02d}_{ds.replace('+', '_')}.png", dpi=200, facecolor="white"); plt.close(fig)
print("ok")
