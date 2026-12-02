# Due figure per la tesi (dalle etichette delle immagini dei dataset):
# 1) capsule riprodotte cambiando la scena (G1-G3), identiche per FLUX e classico; 2) difetti creati in G4 per metodo.
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt, matplotlib.patches as mp
C = {"buone": "#2a78d6", "rotte": "#eb6834", "vuote": "#1baf7a"}; T, T2, GR = "#1f1e1c", "#5f5e5a", "#e6e5e0"
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})
def fmt(n): return f"{n:,}".replace(",", ".")

# --- figura 1
G = [("G1 · gialle, dal bianco al telo verde", 16, (43, 62, 0)), ("G2a · verdi, dal telo verde al bianco", 79, (897, 95, 25)),
     ("G2b · verdi sul bianco, luce calda o fredda", 56, (552, 100, 150)), ("G3 · verdi sul telo verde, luce calda o fredda", 58, (598, 100, 150))]
fig, ax = plt.subplots(figsize=(9, 4.3))
for i, (nome, nimg, v) in enumerate(G):
    y = len(G) - 1 - i; left = 0
    for st, n in zip(C, v):
        if n: ax.barh(y, n, left=left, color=C[st], height=0.6, edgecolor="white", linewidth=2)
        if n >= 60: ax.text(left + n / 2, y, fmt(n), ha="center", va="center", color="white", fontsize=9, fontweight="bold")
        left += n
    ax.text(left + 15, y, f"{fmt(sum(v))} capsule · {nimg} immagini", va="center", fontsize=9, color=T2)
ax.set_yticks(range(len(G))); ax.set_yticklabels([g[0] for g in G][::-1], color=T)
ax.set_xlim(0, 1550); ax.set_xlabel("capsule", color=T2); ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", colors=T2)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#b5b4ad"); ax.grid(axis="x", color=GR, lw=0.7); ax.set_axisbelow(True)
fig.text(0.012, 0.955, "Cambiare la scena: 2772 capsule riprodotte con il loro stato", fontsize=13, fontweight="bold", color=T)
fig.text(0.012, 0.895, "FLUX e metodo classico, gruppi G1–G3 (209 immagini). Le capsule sono le stesse per i due metodi: nessuna cambia stato.", fontsize=9, color=T2)
fig.legend(handles=[mp.Patch(color=C[k], label=f"{k} ({fmt(n)})") for k, n in zip(C, (2090, 357, 325))], loc="upper left",
           bbox_to_anchor=(0.005, 0.87), ncol=3, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.8)); fig.savefig("figura_scena_G1-G3.png", dpi=220, facecolor="white"); plt.close(fig)

# --- figura 2
M = [("FLUX", (0, 1), "1 su 258 (una vuota)"), ("DefectFill", (93, 42), "135 su 258 dopo il controllo"), ("Classico (copia-incolla)", (189, 69), "258 su 258, senza filtro")]
fig, ax = plt.subplots(figsize=(9, 3.4))
for i, (nome, (r, v), nota) in enumerate(M):
    y = len(M) - 1 - i
    ax.barh(y, 258, color="#f1f0ec", height=0.6, edgecolor="#d6d5cf", linewidth=1, zorder=1)
    ax.barh(y, r, color=C["rotte"], height=0.6, edgecolor="white", linewidth=2, zorder=2)
    ax.barh(y, v, left=r, color=C["vuote"], height=0.6, edgecolor="white", linewidth=2, zorder=2)
    if r >= 20: ax.text(r / 2, y, str(r), ha="center", va="center", color="white", fontsize=9, fontweight="bold", zorder=3)
    if v >= 20: ax.text(r + v / 2, y, str(v), ha="center", va="center", color="white", fontsize=9, fontweight="bold", zorder=3)
    ax.text(266, y, nota, va="center", fontsize=9, color=T2)
ax.set_yticks(range(len(M))); ax.set_yticklabels([m[0] for m in M][::-1], color=T, fontsize=10.5)
ax.set_xlim(0, 400); ax.set_xticks([0, 50, 100, 150, 200, 258]); ax.set_xlabel("difetti tenuti (fondo chiaro = 258 richiesti)", color=T2)
ax.tick_params(axis="y", length=0); ax.tick_params(axis="x", colors=T2)
for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
ax.spines["bottom"].set_color("#b5b4ad")
fig.text(0.012, 0.94, "Creare difetti: quanti dei 258 richiesti entrano nei dataset (G4)", fontsize=13, fontweight="bold", color=T)
fig.text(0.012, 0.865, "Stesse 258 capsule buone per i tre metodi. FLUX: 1 vuota. DefectFill: 93 rotte, 42 vuote. Classico: 189 rotte, 69 vuote.", fontsize=9, color=T2)
fig.legend(handles=[mp.Patch(color=C["rotte"], label="rotte create"), mp.Patch(color=C["vuote"], label="vuote create")], loc="upper left",
           bbox_to_anchor=(0.005, 0.83), ncol=2, frameon=False)
fig.tight_layout(rect=(0, 0, 1, 0.73)); fig.savefig("figura_difetti_G4.png", dpi=220, facecolor="white"); plt.close(fig)
print("ok")
