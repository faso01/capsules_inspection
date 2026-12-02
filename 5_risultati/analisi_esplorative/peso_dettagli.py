# Analisi esplorativa (23/11/2026) sulla stima del peso, dalle misure gia' salvate (bolle_misure.csv), stessa retta di
# valuta_peso.py (P-RETTA tarata su tutto il 28/7, applicata al 3/8). Misure nuove, descrittive:
#  - quante capsule del 3/8 sono stimate entro 0,10 e 0,20 g;
#  - sottopeso riconosciute con la soglia 5,60 g applicata al peso stimato;
#  - classi d'aria: per ogni classe, numero di capsule, sottopeso, peso medio misurato.
import numpy as np, pandas as pd
T = pd.read_csv("/mnt/attach/outputs/valfin/risultati/bolle_misure.csv")
MIS = ["B-MANO", "B-SEG", "B-UNET", "B-HOUGH"]; S = 5.60
g28, g38 = T[T.lotto == "28/7"], T[T.lotto == "3/8"]
r3, r5 = [], []
peso_medio = g28.peso_g.mean()
for c in MIS + ["peso medio"]:
    y = g38.peso_g.values
    if c == "peso medio": q = np.full(len(y), peso_medio)
    else:
        t = g28[g28[c].notna()]; b, a = np.polyfit(t[c], t.peso_g, 1); q = a + b * g38[c].values
    e = np.abs(q - y); vs, ps = y < S, q < S
    r3.append(dict(misura=c, errore_medio=e.mean(), entro_010=(e <= 0.10).sum(), entro_020=(e <= 0.20).sum(), n=len(y),
                   sottopeso_vere=vs.sum(), sottopeso_riconosciute=(vs & ps).sum(), normali=(~vs).sum(),
                   normali_segnalate=(~vs & ps).sum(), corrette=(vs == ps).sum()))
for lotto, gg in (("28/7", g28), ("3/8", g38)):
    for c in MIS:
        g = gg[gg[c].notna()].copy(); g["aria"] = 100 * g[c] ** 2; g["sotto"] = g.peso_g < S
        t28 = g28[g28[c].notna()]; fisse = np.percentile(100 * t28[c] ** 2, [100 / 3, 200 / 3])
        for nome, soglie in (("terzili del lotto", np.percentile(g["aria"], [100 / 3, 200 / 3])), ("soglie fisse del 28/7", fisse)):
            g["classe"] = np.digitize(g["aria"], soglie)
            for k, nomec in enumerate(["poca", "media", "molta"]):
                h = g[g.classe == k]
                r5.append(dict(lotto=lotto, misura=c, soglie=nome, classe=nomec, capsule=len(h), sottopeso=int(h.sotto.sum()),
                               normali=int((~h.sotto).sum()), peso_medio=h.peso_g.mean() if len(h) else np.nan,
                               soglia_bassa=soglie[0], soglia_alta=soglie[1]))
A = pd.DataFrame(r3); B = pd.DataFrame(r5)
A.to_csv("peso_capsule_indovinate.csv", index=False); B.to_csv("peso_classi_aria.csv", index=False)
pd.set_option("display.width", 220); print(A.round(3).to_string(index=False)); print(B[B.lotto == "3/8"].round(2).to_string(index=False))
print(B[(B.lotto == "28/7") & (B.soglie == "terzili del lotto") & B.misura.isin(["B-SEG", "B-MANO"])].round(2).to_string(index=False))
