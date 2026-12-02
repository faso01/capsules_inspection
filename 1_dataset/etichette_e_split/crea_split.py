# Crea split.csv: una riga per foto con insieme (addestramento / test_interno / test_esterno), conteggi e impronta SHA-256.
# Uso, dalla cartella test_fisso:  python crea_split.py
import hashlib, os, sys, csv
import pandas as pd
QUI = os.path.dirname(os.path.abspath(__file__))
TF = os.path.dirname(QUI)
DC = os.path.dirname(TF)
T = os.path.dirname(DC)
TEST_INTERNO = ["20260803_giallo", "20260908_verde", "20260908_blu", "bianco_20261013", "bianco_20261015"]
CARTELLE = {"verde": os.path.join(T, "Fase 1 - Detection", "raw_images"),
            "bianco_20261013": os.path.join(T, "Foto Progetto tirocinio", "bianco_20261013"),
            "bianco_20261014": os.path.join(T, "Foto Progetto tirocinio", "bianco_20261014"),
            "bianco_20261015": os.path.join(T, "Foto Progetto tirocinio", "bianco_cps_verdi_20261510")}
def sha(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()
m = pd.read_csv(os.path.join(TF, "master", "capsule_master.csv"))
m["stato"] = m["defect_type"].fillna("buona")
righe = []
for (img, batch), g in m.groupby(["image_id", "batch"]):
    cart = CARTELLE.get(batch, CARTELLE["verde"])
    p = os.path.join(cart, img + ".jpg")
    if not os.path.exists(p):
        sys.exit("foto mancante: " + p)
    c = g["stato"].value_counts()
    righe.append(dict(foto=img, sessione=batch, sfondo=g["sfondo"].iloc[0], colore=g["color"].iloc[0],
                      insieme="test_interno" if batch in TEST_INTERNO else "addestramento",
                      capsule=len(g), buone=int(c.get("buona", 0)), rotte=int(c.get("rotta_tagliata", 0)),
                      vuote=int(c.get("vuota", 0)), pesate=int(g["weight_g"].notna().sum()),
                      percorso=os.path.relpath(p, T), sha256=sha(p)))
PF = os.path.join(DC, "programma_solo_yolo", "prova_finale")
for col, nome in (("giallo", "gialle"), ("verde", "verdi")):
    fg = pd.read_csv(os.path.join(PF, "esito_" + nome, "foglio_" + nome + ".csv"), sep=";", encoding="utf-8-sig")
    for img, g in fg.groupby("foto"):
        p = os.path.join(PF, "foto", nome, img)
        s = g["stato"].astype(str).str.strip().str.lower()
        righe.append(dict(foto=os.path.splitext(img)[0], sessione="20261030_" + nome, sfondo="bianco", colore=col,
                          insieme="test_esterno", capsule=int((s != "x").sum()), buone=int((s == "b").sum()),
                          rotte=int((s == "r").sum()), vuote=int((s == "v").sum()), pesate=0,
                          percorso=os.path.relpath(p, T), sha256=sha(p)))
out = pd.DataFrame(righe).sort_values(["insieme", "sessione", "foto"])
out.to_csv(os.path.join(TF, "split.csv"), index=False)
print(out.groupby(["insieme", "sessione"])[["capsule", "buone", "rotte", "vuote", "pesate"]].sum().assign(foto=out.groupby(["insieme", "sessione"]).size()))
print(out.groupby("insieme")[["capsule", "buone", "rotte", "vuote"]].sum().assign(foto=out.groupby("insieme").size()))
