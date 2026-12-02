# -*- coding: utf-8 -*-
"""Crea il piano delle generazioni FLUX del test fisso (5/11/2026), prima di qualsiasi generazione.
Scrive piano.csv (una riga per lavoro) e capsule_box.csv (riquadri e stati di tutte le capsule delle foto usate).
Uso: python crea_piano.py --master capsule_master.csv --split split.csv --out .
Seed fisso 20261105: la scelta delle capsule di G4 e degli stati richiesti non dipende da nessun risultato."""
import argparse, random
import pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--master", required=True); ap.add_argument("--split", required=True); ap.add_argument("--out", default=".")
ap.add_argument("--quota-g4", type=float, default=0.25)
a = ap.parse_args()
SEED = 20261105
m = pd.read_csv(a.master); m["stato"] = m["defect_type"].fillna("buona")
s = pd.read_csv(a.split)
ins = dict(zip(s["sessione"], s["insieme"]))
assert set(m["batch"]) <= set(ins), "sessioni non nello split"
foto_di = lambda sess: sorted(m.loc[m["batch"] == sess, "image_id"].unique())

righe = []
def intera(gruppo, uso, job, foto, sess, variante):
    righe.append(dict(gruppo=gruppo, uso=uso, job=job, tipo="intera", foto=foto, sessione=sess, variante=variante,
                      capsule_id="", stato_orig="", richiesta=variante))

# G1: 14/10 gialle (bianco, addestramento) -> telo verde, luce neutra e calda
for f in foto_di("bianco_20261014"):
    for v in ("verde_neutra", "verde_calda"):
        intera("G1", "addestramento", 3, f, "bianco_20261014", v)
# G2b: verdi del telo verde (27/7, 11/9 verdi) -> bianco, luce calda e fredda
for sess in ("20260727_verde", "20260911_verde"):
    for f in foto_di(sess):
        for v in ("bianco_calda", "bianco_fredda"):
            intera("G2b", "addestramento", 3, f, sess, v)
# G3: stesse verdi, luce calda e fredda sul telo verde
for sess in ("20260727_verde", "20260911_verde"):
    for f in foto_di(sess):
        for v in ("luce_calda_verde", "luce_fredda_verde"):
            intera("G3", "addestramento", 4, f, sess, v)
# R3: 3/8 (test) -> bianco, prompt del 28/10
for f in foto_di("20260803_giallo"):
    intera("R3", "robustezza", 4, f, "20260803_giallo", "bianco_28-10")
# R1: 15/10 (test) con tre luci
for f in foto_di("bianco_20261015"):
    for v in ("luce_calda_bianco", "luce_neutra_bianco", "luce_fredda_bianco"):
        intera("R1", "robustezza", 5, f, "bianco_20261015", v)

rng = random.Random(SEED)
# G4: nelle sessioni di sole buone (24/7 blu, 27/7 verdi, 28/7 gialle) e nel 31/8, circa il 25% delle buone diventa
# rotta (tutti i colori) o vuota (solo gialle e verdi: le blu vuote non esistono). Modifica locale.
g4 = []
for sess in ("20260724_blu", "20260727_verde", "20260728_giallo", "20260831_giallo"):
    for f in foto_di(sess):
        b = m[(m["image_id"] == f) & (m["stato"] == "buona")].sort_values("capsule_id")
        n = max(1, round(a.quota_g4 * len(b)))
        for _, r in b.sample(n=n, random_state=rng.randrange(10 ** 9)).iterrows():
            st = "rotta" if r["color"] == "blu" or rng.random() < 0.6 else "vuota"
            g4.append(dict(gruppo="G4", uso="addestramento", job=0, tipo="locale", foto=f, sessione=sess, variante=st,
                           capsule_id=r["capsule_id"], stato_orig="buona", richiesta=st))
half = (len(g4) + 1) // 2
for i, r in enumerate(g4):
    r["job"] = 1 if i < half else 2
righe += g4
# R2: 13/10 (test): pozza tolta attorno alle rotte, macchia aggiunta accanto alle buone. La capsula non si tocca.
for _, r in m[m["batch"] == "bianco_20261013"].sort_values("capsule_id").iterrows():
    v = "togli_pozza" if r["stato"] == "rotta_tagliata" else "aggiungi_macchia"
    righe.append(dict(gruppo="R2", uso="robustezza", job=6, tipo="locale", foto=r["image_id"], sessione=r["batch"],
                      variante=v, capsule_id=r["capsule_id"], stato_orig=r["stato"], richiesta=v))

p = pd.DataFrame(righe)
p.insert(0, "lavoro", [f"L{i:04d}" for i in range(1, len(p) + 1)])
p["seed"] = 0
for _, r in p.iterrows():   # controlli: niente foto di test in addestramento
    assert (ins[r["sessione"]] == "addestramento") == (r["uso"] == "addestramento"), r.to_dict()
p.to_csv(f"{a.out}/piano.csv", index=False)
fotos = set(p["foto"])
cb = m[m["image_id"].isin(fotos)][["image_id", "batch", "capsule_id", "color", "stato", "bbox_x", "bbox_y", "bbox_w", "bbox_h"]]
cb.rename(columns={"image_id": "foto", "batch": "sessione"}).to_csv(f"{a.out}/capsule_box.csv", index=False)
print(p.groupby(["job", "gruppo", "tipo"]).size().to_string())
print(p[p.gruppo == "G4"].groupby(["sessione", "richiesta"]).size().to_string())
print("totale lavori:", len(p), "foto coinvolte:", len(fotos))
