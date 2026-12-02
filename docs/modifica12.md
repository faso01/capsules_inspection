
### Modifica 12 – 17/11/2026, ore 17:55 (ora italiana): seconda fase, la griglia completa 4 modelli × 6 dataset

**Richiesta dei relatori (riunione del 17/11).** Ogni classificatore dello stato va addestrato su ogni dataset e testato, non solo YOLO. Questa modifica è scritta **prima** di qualsiasi addestramento della seconda fase.

**Il test è già stato usato il 13/11, e lo si dichiara.** I risultati della prima fase sono noti. Per limitare l'effetto di questa conoscenza valgono quattro vincoli:
1. nessuna impostazione dei modelli cambia rispetto al 5/11;
2. le immagini sintetiche sono quelle già generate, filtrate e controllate prima del 13/11;
3. la griglia è stata chiesta dai relatori, non scelta guardando i risultati;
4. ogni casella si addestra e si valuta una volta sola, e si riportano tutte.

**La griglia.**

| | R | R+FLUX | R+CLASSICO | R+DF | R+FLUX+CLASSICO | R+FLUX+CLASSICO+DF |
|---|---|---|---|---|---|---|
| C-YOLO | prima fase | prima fase | prima fase | prima fase | prima fase | **nuovo** |
| C-CNNp | prima fase | **nuovo** | **nuovo** | **nuovo** | **nuovo** | **nuovo** |
| C-LR | prima fase | **nuovo** | **nuovo** | **nuovo** | **nuovo** | **nuovo** |
| C-CNN0 | prima fase | **nuovo** | **nuovo** | **nuovo** | **nuovo** | **nuovo** |

**I dataset**, definiti dalle liste già registrate (`bracci_principali/bracci/bracci.json` e `defectfill/bracci_df_test_fisso/bracci_df/bracci.json`):
- R+FLUX, R+CLASSICO e R+FLUX+CLASSICO: le 103 foto reali più le 210 immagini del braccio con lo stesso nome;
- R+DF: le 103 foto reali più le 74 foto di G4 con le 135 modifiche DefectFill tenute;
- **R+FLUX+CLASSICO+DF** (nuovo): le 103 foto reali, più le 210 immagini di R+FLUX+CLASSICO (stessa moneta), più le 74 foto di R+DF, cioè 387 immagini.
  - Una foto di G4 compare in entrambi gli insiemi aggiunti: nel misto con la sua unica modifica FLUX o classica, in R+DF con le modifiche DefectFill. Si tengono entrambe le versioni, come nei bracci da cui vengono.
  - Il braccio ha più immagini degli altri. Non ha un controllo con lo stesso numero di copie: lo si dichiara.

**Come si addestra.**
- **C-YOLO, R+FLUX+CLASSICO+DF.** Impostazioni identiche agli altri bracci (`addestra_tf.py`): 50 epoche, 640 px, `hsv_h` 0, niente validazione, `last.pt`, 3 seed. Sulla GPU di giano.
- **C-LR, C-CNN0, C-CNNp** si addestrano sui ritagli dei riquadri delle etichette di ogni immagine del dataset: le 1360 capsule reali più quelle delle immagini sintetiche, con lo stato scritto nelle loro etichette. Ritagli e impostazioni sono identici a quelli del 5/11 (`pezzi_tf.py`, `addestra_cls.py`):
  - C-LR: 110 feature, sfondo stimato sull'immagine sintetica stessa, C 0,3, classi bilanciate, una corsa;
  - C-CNN0: ritaglio 128 → 64 px normalizzato sullo sfondo dell'immagine, 22 epoche, 3 seed;
  - C-CNNp: ritaglio 224 px con lato 1,2 × il riquadro, YOLO26n-cls da ImageNet, 30 epoche, batch 32, 3 seed.
  
  Le epoche restano fisse, quindi con più dati i passi di addestramento aumentano, come nei bracci di YOLO.
- **Dove si addestra.** C-LR e C-CNN0 su CPU nell'ambiente di Claude, come il 5/11. C-CNNp sulla GPU di giano, perché su CPU servirebbero circa 17 ore.
- **Il cambio di macchina per C-CNNp va controllato.** Si riaddestra su giano anche C-CNNp sul solo R (3 seed). La casella R della tabella resta quella del 5/11; la versione su GPU si riporta accanto per mostrare quanto pesa il cambio di macchina.

**Come si valuta.**
- Stesso test interno ed esterno, livello 1 (riquadri veri), stesse misure: AUC media dentro le sessioni, rotte perse, vuote perse e buone scartate a 0,5, per seed e come media.
- Regola di dominanza dei seed. Per ogni modello si confronta ogni dataset con R dello stesso modello, e R+FLUX con R+CLASSICO. McNemar a contorno.
- **Lettura per tendenze.** I confronti nuovi sono 21. Una singola "vittoria" può venire dal caso (5% per confronto). Conta solo un effetto che va nella stessa direzione in più modelli e che non si rovescia sul test esterno.
- C-CNN0 dipende dal telo verde (modifica 11): i suoi risultati sul bianco si leggono con questo limite.

**File.** Tutto in `test_fisso/seconda_fase/`. Le impronte degli script si registrano in `impronte.txt` prima della valutazione.
