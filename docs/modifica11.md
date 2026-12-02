
### Modifica 11 – 13/11/2026, ore 19:10 (ora italiana): come si esegue la valutazione unica

**Prima** di qualsiasi valutazione sul test: nessun numero sul test è stato calcolato. Tutti gli script sono stati collaudati solo su foto di addestramento (`--insieme prova_addestramento`, sessioni sostitutive di addestramento per le prove di robustezza). Sulle foto di test è stato fatto solo un conteggio dei file, senza predizioni.

- **Modelli.** Una sola cartella `runs/` con i 27 modelli (9 bracci × 3 seed). Le impronte SHA-256 dei 27 `last.pt` sono state ricontrollate il 13/11 alle 18:55 e coincidono con `impronte.txt`, come quelle dei 3 C-CNNp. R-CN, C-LR, C-CNN0 e C-CNNp sono quelli del 5/11.
- **Foto.** Le 83 foto di test (61 interne, 22 esterne) sono state copiate dalle cartelle originali, con l'impronta di ognuna confrontata con `split.csv`: nessuna differenza.
- **Correzione di `predici_test.py`, test esterno.** Il foglio `prova_finale_abbinate.csv` scrive lo stato vero per esteso ("buona", "rotta"), non con le lettere b/r/v. Lo script ora accetta entrambe le forme e si ferma se trova uno stato che non riconosce. Riferimento esterno: 174 capsule, 86 buone e 88 rotte, nessuna vuota.
- **Pezzi non rifatti, dichiarati.**
  - R-0 (YOLO26n con i soli pesi COCO) non si rilancia. Si riporta la prova del 19/10: nessuna capsula riconosciuta.
  - P-SENZA (peso senza bolla) non è stato implementato in `valuta_peso.py`: non si riporta.
  - La gemella classica di R2 (macchie del 14/10 incollate) non è stata fatta: T2 ha solo la versione FLUX.
- **R2 composto il 13/11** con `componi.py` v2 (`--accorda`, modifica 4) sulle 11 foto del 13/10 (92 capsule: 50 rotte con pozza tolta, 42 buone con macchia aggiunta). Guardando una foto composta, prima di qualsiasi predizione, si vedono i bordi rettangolari delle zone ricomposte e un alone attorno ad alcune capsule. Il controllo a occhio dei 20 ritagli previsto in 7.2 bis non è ancora fatto. **T2 si riporta come esplorativa**: un cambio del punteggio può dipendere dalla pozza o da questi artefatti.
- **Filtro e riconoscimento in R1 e R3.** Il filtro delle immagini FLUX usa il modello R seed 0, cioè uno dei modelli misurati nelle prove di robustezza. Sulle immagini filtrate il riconoscimento di quel modello è perfetto per costruzione. Quindi, per il riconoscimento, la misura principale è su **tutte** le immagini; le filtrate si riportano accanto. Per lo stato si riportano entrambe, e come controllo (7.2) le sole capsule dei campioni alla cieca confermate da Andrea: `controlli_flux/confermate_R1_R3.csv`, 50 + 50 capsule.
- **T4, attuazione.** Ogni foto si porta prima alla scala che vede il modello: lato lungo 640 px, INTER_AREA. Poi si applicano:
  - sfocatura gaussiana σ 1, 2, 4 px;
  - rumore gaussiano σ 5, 10, 20, con un seme fisso per foto (CRC32 del nome + σ);
  - JPEG qualità 50, 30, 10 (OpenCV);
  - luminosità ×0,6, ×0,8, ×1,2, ×1,4.
  
  Il riferimento di T4 è la stessa foto a 640 px senza trasformazioni. T1 si applica sui valori sRGB a piena risoluzione. Per tutte le prove il modello A è il braccio R: 3 seed più l'insieme dei 3 con la fusione del programma.
- **Confronti pre-registrati** (`confronti_preregistrati.py`), estratti dalle uscite di `valuta_test.py` senza misure nuove.
  - Domande D1, D2, D3, braccio B e DefectFill, come nella sezione 7.1 ter e nelle modifiche 7 e 9.
  - "Il migliore dei due" per R+FLUX+CLASSICO è il braccio con la media dei seed dell'AUC media del test interno più alta.
  - Le catene K1 e K2 si confrontano solo con la regola di dominanza: McNemar non si calcola, perché le righe sono di livelli diversi.
  - Per i bracci, C-YOLO è valutato sui propri riquadri abbinati ai veri (livello 1).
  - Il test esterno e le sessioni a cui punta ogni gruppo si riportano, ma non decidono.
- **Cosa si è visto nel collaudo, su foto di addestramento: C-CNN0 sul bianco.** Sulle 74 capsule bianche del 14/10, che sono di addestramento, C-CNN0 scarta tutte le 32 buone (AUC 0,94). Sulle altre 1286 capsule di addestramento ha AUC 0,999. La causa è il pezzo congelato della prova 3: normalizza il ritaglio con il colore del telo verde (`det_cnn.estimate_bg`), che sul bianco non esiste. Non è un errore dello script di predizione: le probabilità coincidono con quelle calcolate dalla cache di addestramento entro 10⁻⁵. Il pezzo resta invariato, come prevede la sezione 5.2. Ci si aspetta che C-CNN0 vada male sulle sessioni bianche del test (13/10, 15/10): lo si dichiara ora.
- **Ordine di esecuzione:**
  1. predizioni e metriche sul test interno ed esterno, una volta sola, per tutti gli approcci e i 9 bracci;
  2. confronti pre-registrati;
  3. bolla e peso sul 3/8;
  4. robustezza T1-T4.
  
  I risultati vanno in `test_fisso/valutazione_finale/` e non cambiano nessun modello né soglia.

Impronte SHA-256 registrate in `impronte.txt` (sezione VALUTAZIONE FINALE).
