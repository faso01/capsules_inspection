"""
make_detect_dataset.py

Dal CSV master e dalle foto originali costruisce:
  <out>/images/<image_id>.jpg    foto raddrizzate secondo l'EXIF (tag rimosso)
  <out>/labels/<image_id>.txt    una riga per capsula: classe xc yc w h (normalizzati)
  <out>/index.csv                una riga per foto: sessione, colore, capsule per classe
  <out>/folds/<nome>/{train.txt,test.txt,data.yaml}   per ogni prova di validazione

Prove (fold):
  photo5_f0..f4   validazione incrociata per FOTO: 5 gruppi, stratificati per
                  (ha rotte, ha vuote, colore, sfondo). Ogni foto e' nel test una volta.
  sess_<batch>    leave-one-session-out: il test e' una sessione intera
                  (batch del CSV), l'addestramento tutte le altre.
  bg_<sfondo>     (v2, solo se ci sono almeno due sfondi) leave-one-background-out:
                  il test sono TUTTE le foto di quello sfondo, l'addestramento solo
                  le foto degli altri sfondi. Misura quanto il modello dipende dallo sfondo.

v2: --csv puo' essere il capsule_master.csv di build_master.py (colonna 'sfondo';
se manca, lo sfondo e' 'verde'); --raw-dir si puo' ripetere (una cartella per sessione);
una foto puo' contenere capsule di colori diversi (colore 'misto').

La classe viene dal CSV (defect_type; vuoto = buona), non dall'export di CVAT,
che ha una sola classe. Le foto di test non vengono mai ruotate/aumentate.
Con --rot90 si creano copie ruotate di 90/180/270 gradi, usate SOLO nelle liste
di addestramento (mai nel test) e sempre insieme alla foto di origine.

Uso:
    python make_detect_dataset.py --csv capsules.csv --raw-dir ./raw_images --out ./det_data
    python make_detect_dataset.py --csv master/capsule_master.csv --raw-dir raw_images --raw-dir bianco_1013 --out det_data_v2
"""

import argparse
import random
import re
from collections import defaultdict
from pathlib import Path

from PIL import Image, ImageOps

from det_common import CLASSES, fingerprint, group_by_image, label_text, read_capsules


def norm_key(name):
    """Chiave di confronto: minuscolo, senza estensione, underscore ripetuti ridotti a uno."""
    return re.sub(r"_+", "_", Path(name).stem.lower())


def find_raw_files(raw_dirs):
    """Indice delle foto nelle cartelle (jpg/jpeg/png, anche con nomi con '__')."""
    idx = {}
    for raw_dir in raw_dirs:
        for p in Path(raw_dir).iterdir():
            if p.suffix.lower() in (".jpg", ".jpeg", ".png"):
                k = norm_key(p.name)
                if k in idx:
                    raise SystemExit(f"Due file con lo stesso nome normalizzato: {idx[k]}, {p}")
                idx[k] = p
    return idx


def rot_box(box, deg):
    """Riquadro (xc,yc,w,h) normalizzato dopo una rotazione ANTIORARIA di deg gradi."""
    x, y, w, h = box
    if deg == 90:
        return (y, 1 - x, h, w)
    if deg == 180:
        return (1 - x, 1 - y, w, h)
    if deg == 270:
        return (1 - y, x, h, w)
    raise ValueError(deg)


def build_folds(index, seed, n_folds=5):
    """index: image_id -> dict(batch, color, counts). Restituisce {nome: (train_ids, test_ids)}."""
    ids = sorted(index)
    folds = {}
    # --- per foto, stratificato ---
    groups = defaultdict(list)
    for i in ids:
        c = index[i]["counts"]
        groups[(c[1] > 0, c[2] > 0, index[i]["color"], index[i]["sfondo"])].append(i)
    rng = random.Random(seed)
    assign = {}
    counter = 0
    for key in sorted(groups, key=str):
        members = groups[key][:]
        rng.shuffle(members)
        for i in members:
            assign[i] = counter % n_folds
            counter += 1
    for f in range(n_folds):
        test = [i for i in ids if assign[i] == f]
        train = [i for i in ids if assign[i] != f]
        folds[f"photo5_f{f}"] = (train, test)
    # --- per sessione ---
    for b in sorted({index[i]["batch"] for i in ids}):
        test = [i for i in ids if index[i]["batch"] == b]
        train = [i for i in ids if index[i]["batch"] != b]
        folds[f"sess_{b}"] = (train, test)
    # --- per sfondo (v2): addestramento su tutti gli altri sfondi, test su questo ---
    sfondi = sorted({index[i]["sfondo"] for i in ids})
    if len(sfondi) > 1:
        for sf in sfondi:
            test = [i for i in ids if index[i]["sfondo"] == sf]
            train = [i for i in ids if index[i]["sfondo"] != sf]
            folds[f"bg_{sf}"] = (train, test)
    # modello finale: tutte le foto in addestramento. NON usare per valutare (il test coincide col train)
    folds["final_all"] = (ids, ids)
    return folds


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--raw-dir", required=True, action="append",
                    help="foto originali: <image_id>.jpg (ripetibile: una cartella per sessione)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--rot90", action="store_true", help="crea copie ruotate per l'addestramento")
    args = ap.parse_args()

    out = Path(args.out).resolve()
    (out / "images").mkdir(parents=True, exist_ok=True)
    (out / "labels").mkdir(parents=True, exist_ok=True)

    rows = read_capsules(args.csv)
    by_img = group_by_image(rows)
    raw_idx = find_raw_files(args.raw_dir)
    missing = [i for i in by_img if norm_key(i) not in raw_idx]
    if missing:
        raise SystemExit(f"Foto mancanti ({len(missing)}): {missing[:10]}")

    index = {}
    for iid, items in sorted(by_img.items()):
        batches = {r["batch"] for r in items}
        colors = {r["color"] for r in items}
        sfondi = {r["sfondo"] for r in items}
        if len(batches) != 1 or len(sfondi) != 1:
            raise SystemExit(f"{iid}: sessioni o sfondi diversi nella stessa foto: {batches} {sfondi}")
        color = colors.pop() if len(colors) == 1 else "misto"   # v2: colori diversi nella stessa foto ammessi
        img = ImageOps.exif_transpose(Image.open(raw_idx[norm_key(iid)])).convert("RGB")
        img.save(out / "images" / f"{iid}.jpg", quality=95)   # niente tag EXIF: pixel gia' raddrizzati
        (out / "labels" / f"{iid}.txt").write_text(label_text(items))
        counts = [sum(1 for r in items if r["cls"] == c) for c in range(len(CLASSES))]
        index[iid] = {"batch": batches.pop(), "color": color, "sfondo": sfondi.pop(), "counts": counts, "size": img.size}
        if args.rot90:
            for deg in (90, 180, 270):
                rimg = img.rotate(deg, expand=True)           # antioraria
                rimg.save(out / "images" / f"{iid}_r{deg}.jpg", quality=95)
                rit = [dict(r, box=rot_box(r["box"], deg)) for r in items]
                (out / "labels" / f"{iid}_r{deg}.txt").write_text(label_text(rit))

    with open(out / "index.csv", "w", encoding="utf-8") as f:
        f.write("image_id,batch,color,sfondo,width,height," + ",".join(CLASSES) + "\n")
        for iid, v in sorted(index.items()):
            f.write(f"{iid},{v['batch']},{v['color']},{v['sfondo']},{v['size'][0]},{v['size'][1]}," +
                    ",".join(map(str, v["counts"])) + "\n")

    folds = build_folds(index, args.seed)
    for name, (train, test) in folds.items():
        d = out / "folds" / name
        d.mkdir(parents=True, exist_ok=True)
        tr = [out / "images" / f"{i}.jpg" for i in train]
        if args.rot90:
            tr += [out / "images" / f"{i}_r{deg}.jpg" for i in train for deg in (90, 180, 270)]
        te = [out / "images" / f"{i}.jpg" for i in test]
        (d / "train.txt").write_text("\n".join(map(str, tr)) + "\n")
        (d / "test.txt").write_text("\n".join(map(str, te)) + "\n")
        names = "\n".join(f"  {i}: {c}" for i, c in enumerate(CLASSES))
        (d / "data.yaml").write_text(f"path: {out}\ntrain: {d / 'train.txt'}\nval: {d / 'test.txt'}\nnames:\n{names}\n")
        ct = [sum(index[i]["counts"][c] for i in test) for c in range(len(CLASSES))]
        print(f"{name:34s} train {len(train):3d} foto | test {len(test):3d} foto, capsule (buona, rotta, vuota) = {ct}")

    allc = [sum(v["counts"][c] for v in index.values()) for c in range(len(CLASSES))]
    print(f"\n{len(index)} foto, capsule {sum(allc)} (buona, rotta, vuota) = {allc}")
    for sf in sorted({v["sfondo"] for v in index.values()}):
        n = sum(1 for v in index.values() if v["sfondo"] == sf)
        c = [sum(v["counts"][k] for v in index.values() if v["sfondo"] == sf) for k in range(len(CLASSES))]
        print(f"  sfondo {sf}: {n} foto, capsule (buona, rotta, vuota) = {c}")
    print("impronta dataset:", fingerprint([out / 'images' / f'{i}.jpg' for i in index]))


if __name__ == "__main__":
    main()
