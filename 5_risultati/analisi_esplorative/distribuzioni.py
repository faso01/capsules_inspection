# Distribuzione per classe delle capsule aggiunte da ciascun metodo (conteggi dalle etichette delle immagini dei dataset).
# "creati" = capsule buone trasformate in difettose dal metodo; il resto viene dalle foto di partenza con il suo stato.
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
GRIGIO, BLU, TESTO, TESTO2 = "#b5b4ad", "#2a78d6", "#1f1e1c", "#5f5e5a"
CL = ["buone", "rotte", "vuote"]
# (etichetta, immagini, {classe: (dalle foto di partenza, creati dal metodo)})
METODI = {
 "flux": ("FLUX.1 Kontext", "Cambia sfondo e luce: aggiunge capsule, quasi nessun difetto nuovo (1 su 2776)",
          [("R+FLUX · 210 immagini (G1–G4)", {"buone": (2093, 0), "rotte": (357, 0), "vuote": (325, 1)})]),
 "classico": ("Metodo classico", "Stessi cambi di sfondo e luce di FLUX; in G4 il copia-incolla crea fino a 258 difetti",
          [("R+CLASSICO · 210 immagini (G1–G4)", {"buone": (2093, 0), "rotte": (357, 0), "vuote": (325, 1)}),
           ("R+G4CLK · 74 immagini, stesse 135 capsule di DefectFill", {"buone": (916, 0), "rotte": (10, 93), "vuote": (0, 42)}),
           ("R+G4CL · 74 immagini, tutti i 258 difetti", {"buone": (793, 0), "rotte": (10, 189), "vuote": (0, 69)})]),
 "defectfill": ("DefectFill", "Solo difetti: 135 capsule buone trasformate in difettose (93 rotte, 42 vuote)",
          [("R+DF · 74 immagini (G4)", {"buone": (916, 0), "rotte": (10, 93), "vuote": (0, 42)})]),
}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9.5})
XMAX = 2400
for chiave, (nome, sotto, gruppi) in METODI.items():
    n = len(gruppi); fig, axs = plt.subplots(n, 1, figsize=(9, 1.25 + 1.5 * n), squeeze=False)
    for ax, (etich, dati) in zip(axs[:, 0], gruppi):
        ys = range(len(CL))[::-1]
        for y, c in zip(ys, CL):
            a, b = dati[c]
            ax.barh(y, a, color=GRIGIO, height=0.62, edgecolor="white", linewidth=1.5)
            if b: ax.barh(y, b, left=a, color=BLU, height=0.62, edgecolor="white", linewidth=1.5)
            tot = a + b; tot_all = sum(sum(v) for v in dati.values())
            lab = f"{tot:,}".replace(",", ".") + f"  ({100 * tot / tot_all:.0f}%)".replace(".", ",")
            if b: lab += f"  · {b} " + ("creato" if b == 1 else "creati")
            ax.text(tot + 25, y, lab, va="center", fontsize=9, color=TESTO)
        ax.set_yticks(list(ys)); ax.set_yticklabels(CL, color=TESTO); ax.set_xlim(0, XMAX)
        ax.set_title(etich, loc="left", fontsize=10, color=TESTO2, pad=4)
        for sp in ("top", "right", "left"): ax.spines[sp].set_visible(False)
        ax.spines["bottom"].set_color("#d6d5cf"); ax.tick_params(axis="x", colors=TESTO2); ax.tick_params(axis="y", length=0)
        ax.grid(axis="x", color="#ecebe6", lw=0.7); ax.set_axisbelow(True)
    axs[-1, 0].set_xlabel("capsule aggiunte al dataset", color=TESTO2)
    fig.suptitle(nome, x=0.012, y=0.99, ha="left", fontsize=13, fontweight="bold", color=TESTO)
    fig.text(0.012, 1 - 0.45 / fig.get_figheight(), sotto, fontsize=9.5, color=TESTO2)
    import matplotlib.patches as mp
    fig.legend(handles=[mp.Patch(color=GRIGIO, label="stato della foto di partenza"), mp.Patch(color=BLU, label="difetto creato dal metodo")],
               loc="upper left", bbox_to_anchor=(0.005, 1 - 0.55 / fig.get_figheight()), ncol=2, frameon=False, fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 1 - 0.78 / fig.get_figheight()))
    fig.savefig(f"distribuzione_{chiave}.png", dpi=220, facecolor="white"); plt.close(fig)
print("ok")
