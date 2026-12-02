# Valutazione unica del test fisso – esito (13/11/2026, 19:07–19:32)

Eseguita una volta, dopo la modifica 11 e la registrazione delle impronte (19:10). Gli script sono stati usati come registrati, senza modifiche dopo il lancio. Nessun modello e nessuna soglia sono stati cambiati.

- **Test interno**: 61 foto, 819 capsule (430 buone, 277 rotte, 112 vuote).
- **Test esterno**: 30/10, 22 foto, 174 capsule (86 buone, 88 rotte). Riferimento: i riquadri del programma congelato con lo stato del foglio cieco.
- **Notazione**: "s0/s1/s2" sono i tre seed; "ins" è l'insieme dei tre; i numeri sono medie dei 3 seed salvo dove indicato.

## D1 – Riconoscimento (errori = non trovate + in più)

| | interno, media seed | interno, ins | esterno, ins |
|---|---|---|---|
| R-YOLO (R) | 3,7 (3/3/5) | 1 | 0 |
| R-CN | 13,7 (27/5/9) | 6 | 0 |

**Regola: non distinguibile.** Un seed di R-CN (5 errori) pareggia il peggior seed di R. R-CN ha un seed molto instabile (26 capsule non trovate).
- **R-0**: dalla prova del 19/10, nessuna capsula riconosciuta.
- **Bracci**: errori da 3,3 a 8,0 sul test interno. Nessun braccio è distinguibile da R, tranne R+COPIE74, peggiore sul test esterno (7 contro 1).

## D2 – Classificazione dello stato

AUC media dentro le sessioni, sul test interno (livello 1, riquadri veri):

| | AUC (media seed) | buone scartate | rotte perse | 15/10 (bianco, luce) | 13/10 (bianco) |
|---|---|---|---|---|---|
| C-YOLO[R] | 0,956 | 112 | 21,3 | 0,903 | 1,000 |
| C-LR | 0,914 | 227 | 10 | 0,776 | 0,981 |
| C-CNN0 | 0,839 | 237 | 8,3 | 0,51 | 0,79 |
| **C-CNNp** | **0,970** | 100 | 12 | 0,906 | 1,000 |

**Esiti della regola:**
- C-CNNp batte C-YOLO[R] sul test interno, ai livelli 1 e 2. McNemar non significativo (p 0,62 e 0,26). Sul test esterno non sono distinguibili.
- C-YOLO[R] batte C-LR e C-CNN0.
- C-CNNp batte C-LR e C-CNN0.
- C-CNN0 crolla sul bianco, come previsto nella modifica 11: AUC 0,28–0,69 sul 15/10, 0,40 un seed sul 13/10.
- Catene: K1 (R-YOLO + C-YOLO) batte K2 (R-CN + C-LR), 0,956 contro 0,926.
- La sessione più difficile per tutti è il 15/10 (luce): nessuno supera 0,95 di AUC.

## D3 – Bracci di addestramento (C-YOLO sui propri riquadri, test interno)

| | AUC per seed | AUC media | buone scartate | rotte perse | vuote perse | esito della regola |
|---|---|---|---|---|---|---|
| R | 0,953 / 0,962 / 0,953 | 0,956 | 112 | 21 | 0,3 | – |
| R+COPIE | 0,966 / 0,975 / 0,949 | 0,963 | 60 | 52 | 4,3 | non distinguibile da R |
| R+FLUX | 0,973 / 0,979 / 0,963 | 0,972 | **12** | **77** | 11 | **"aiuta" contro R** (margine minimo: 0,963 contro 0,962) |
| R+CLASSICO | 0,933 / 0,976 / 0,965 | 0,958 | 34 | 41 | 5 | non distinguibile da R |
| R+FLUX contro R+CLASSICO | | | | | | non distinguibile |
| R+FLUX+CLASSICO | 0,949 / 0,976 / 0,977 | 0,968 | 12 | 82 | 7 | non distinguibile da R+FLUX |

- **Test esterno, che non decide**: R+FLUX ha AUC 0,884 contro 0,903 di R. Non è distinguibile, ma è peggiore in media. McNemar: R+FLUX sbaglia più capsule di R (14 contro 32, p 0,011).
- **Lettura critica**:
  - Il "sì" di R+FLUX sta sull'AUC media, con una separazione di 0,001 tra il seed peggiore di R+FLUX e il migliore di R.
  - A soglia 0,5, tutti i bracci con immagini aggiunte, anche R+COPIE, spostano il punto di lavoro: molte meno buone scartate, molte più rotte perse. R+FLUX perde 77 rotte contro 21. La regola pre-registrata controllava solo le buone scartate, non le rotte perse: è un limite della regola, da dichiarare. Non si cambia a posteriori.
  - Effetti sulle sessioni a cui puntano i gruppi:
    - 3/8 (G1): AUC 1,000 per quasi tutti, nessun margine;
    - 15/10 (G2): R+FLUX 0,909 contro R 0,903;
    - 8/9 verdi (G3): R+FLUX 0,951 contro R 0,901.

## B – Esplorativo: difetti veri incollati (modifica 7)

| | AUC media | buone scartate | rotte perse | esito |
|---|---|---|---|---|
| R+G4CL | **0,982** (0,975 / 0,984 / 0,988) | 34 | 25 | contro R: **"aiuta"**; contro R+COPIE74 (il confronto principale): **non distinguibile** |
| R+COPIE74 | 0,955 (0,931 / 0,955 / 0,978) | 59 | 49 | contro R: non distinguibile |

- R+G4CL ha la media più alta di tutti i bracci. Sull'8/9 verdi arriva a 0,995, contro 0,901 di R. Le rotte perse restano vicine a quelle di R.
- Il confronto principale non passa, perché un seed di R+COPIE74 (0,978) supera il seed peggiore di R+G4CL (0,975). Il McNemar è nettamente a favore di R+G4CL: 71 capsule contro 14, p < 0,001. Lo si riporta come indicazione, non come esito.
- Sul test esterno R+G4CL batte R (0,926 contro 0,903).

## DF – Esplorativo: DefectFill (modifica 9)

| | AUC media | buone scartate | rotte perse |
|---|---|---|---|
| R+DF | 0,965 | 40 | 55 |
| R+G4CLK (stesse capsule, copia-incolla) | **0,982** | 48 | 23 |

- **Esito: il generatore peggiora rispetto al copia-incolla** sulle stesse capsule (dominanza dei seed, McNemar p 0,03). Contro R+COPIE74 non è distinguibile.

## Bolla e peso (3/8, 84 gialle buone)

- **Accordo della bolla con la mano**: B-SEG r 0,954, IoU 0,955; B-UNET r 0,948, IoU 0,936; B-HOUGH r 0,41.
- **Errore medio del peso** (retta del 28/7): B-MANO 0,120 g; B-SEG 0,127 g; B-SEG-tutte349 0,127 g; B-UNET 0,133 g; B-HOUGH 0,162 g; peso medio del 28/7 0,166 g.
  - Con la regola delle 0,01 g, B-SEG è alla pari con la mano e con B-UNET; B-HOUGH perde.
  - AUC delle sottopeso: B-SEG 0,845, mano 0,815.
- **Classi d'aria**: con i terzili del lotto, 15 sottopeso su 19 finiscono in "molta aria". Con le soglie fisse del 28/7 ne finiscono 3 su 19: le soglie non si trasferiscono da un lotto all'altro.
- P-RIT3 (intercetta da 3 pesate) non migliora: 0,128 contro 0,127.

## Robustezza (modelli A = braccio R, insieme)

- **T1, luce (15/10)**:
  - Il guadagno classico sposta il punteggio in modo monotono.
    - Più caldo (k +2): buone scartate da 19 a 56; mediana delle buone +0,36.
    - Più freddo (k −2): rotte perse da 14 a 47; mediana delle rotte −0,46.
  - L'AUC non cambia (0,93). **Prova causale di P1: la luce sposta la soglia, non la separazione.**
  - FLUX va nella stessa direzione: con la fredda, 59 rotte perse.
- **T2 (13/10, FLUX R2, esplorativa)**: nessuna rotta persa, buone scartate da 3 a 8, AUC 1,0. Il modello non dipende dalla pozza, entro i limiti degli artefatti.
- **T3 (3/8 sul bianco)**:
  - Su buone e vuote: FLUX 4 buone scartate su 84, AUC buone/vuote 0,999; classico 0 buone scartate, AUC 1,0.
  - Riconoscimento: 0 non trovate.
  - **Il bianco da solo non fa sbagliare le buone e le vuote del 3/8.**
- **T4 (tutto il test interno, a 640 px)**:
  - Luminosità ±40% e JPEG 50: quasi nessun effetto.
  - Sfocatura σ 4: 22 capsule non trovate, rotte perse da 9 a 75.
  - **Rumore**: già con σ 5 le rotte perse passano da 9 a 132; con σ 20 ci sono 72 capsule non trovate e 277 rotte perse su 277.
  - JPEG 10: 399 buone scartate.
- **Limite emerso**: già il riferimento a 640 px, ridotto con INTER_AREA invece che dentro Ultralytics, scarta 191 buone contro 93 a piena risoluzione, quasi tutte blu dell'8/9.
  - Il punteggio delle blu buone sta vicino alla soglia ed è sensibile a dettagli fini.
  - La soglia 0,5 è il punto fragile del sistema, più dell'AUC.

## Da fare

- Controllo a occhio dei 20 ritagli R2: `controlli_flux/R2_occhio`.
- Risultati nel dossier per la tesi.
