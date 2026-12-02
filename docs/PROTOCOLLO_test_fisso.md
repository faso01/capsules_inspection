# Test fisso: protocollo

Scritto il 4/11/2026 tra le 18:40 e le 19:30, prima di qualsiasi addestramento o valutazione sul test fisso.
Deciso con Andrea il 4/11 (proposta B più il 13/10). Le impronte di questo file e di `split.csv` sono in `impronte.txt`.

**Regola di modifica.** Questo file non si riscrive. Ogni cambiamento si aggiunge in fondo, nella sezione "Modifiche", con data, ora, motivo e la dichiarazione se è stato fatto prima o dopo aver visto risultati sul test.

---

## 1. Perché

Finora ogni approccio è stato misurato con un protocollo suo (due sessioni escluse, una sessione esclusa, uno sfondo escluso), con etichette, seed e post-elaborazione diversi: su 88 esperimenti solo 28 si confrontano direttamente con la baseline. Il test fisso serve a confrontare alla pari i pezzi del sistema (riconoscimento, classificazione, bolla, peso) e l'effetto delle immagini sintetiche (FLUX), tutti sulle stesse foto, con gli stessi seed e le stesse regole scritte prima.

Il test interno contiene apposta le sessioni difficili: con un test di sole sessioni facili tutti gli approcci arriverebbero vicino al massimo e non si distinguerebbero. Misura quindi le condizioni difficili, non la prestazione media; la prestazione su una giornata nuova la dà il test esterno del 30/10.

## 2. Gli insiemi

Fonte: `master/capsule_master.csv`, ricostruito il 4/11 con `detect_v3/build_master.py` da `capsules.csv` (md5 fe211da6…) e dagli export attuali del bianco con le 6 correzioni di P11 (identici, md5 per md5, a quelli della corsa finale). Elenco foto per foto, con impronta SHA-256 di ogni foto, in `split.csv`.

| Insieme | Sessione | Sfondo · colore | Foto | Capsule | Buone | Rotte | Vuote | Pesate |
|---|---|---|---|---|---|---|---|---|
| Addestramento | 23/7 blu | verde · blu | 10 | 40 | 40 | 0 | 0 | 40 |
| | 24/7 blu | verde · blu | 20 | 258 | 258 | 0 | 0 | 258 |
| | 27/7 verdi | verde · verde | 24 | 299 | 299 | 0 | 0 | 299 |
| | 28/7 gialle | verde · giallo | 22 | 305 | 305 | 0 | 0 | 305 |
| | 31/8 gialle | verde · giallo | 8 | 199 | 189 | 10 | 0 | 189 |
| | 11/9 blu | verde · blu | 3 | 60 | 0 | 60 | 0 | 0 |
| | 11/9 verdi | verde · verde | 5 | 125 | 0 | 50 | 75 | 0 |
| | 14/10 gialle | bianco · giallo | 11 | 74 | 32 | 42 | 0 | 0 |
| | **Totale** | | **103** | **1360** | **1123** | **162** | **75** | |
| Test interno | 3/8 gialle | verde · giallo | 15 | 245 | 84 | 79 | 82 | 84 |
| | 8/9 verdi | verde · verde | 6 | 150 | 90 | 30 | 30 | 90 |
| | 8/9 blu | verde · blu | 7 | 140 | 112 | 28 | 0 | 112 |
| | 13/10 gialle | bianco · giallo | 11 | 92 | 42 | 50 | 0 | 0 |
| | 15/10 verdi | bianco · verde | 22 | 192 | 102 | 90 | 0 | 0 |
| | **Totale** | | **61** | **819** | **430** | **277** | **112** | |
| Test esterno | 30/10 gialle e verdi | bianco | 22 | 174 | 86 | 88 | 0 | 0 |

- Escluse come sempre: `img_20260723_164607` (telo vuoto) e `img_20260803_125214` (4 capsule senza stato).
- I 9 video del 10/9 restano fuori dal test fisso: le capsule potrebbero essere le stesse già fotografate.
- Ogni sessione del test interno contiene sia buone sia difettose, quindi l'AUC si calcola in tutte e cinque.

**Cosa comporta questa divisione** (da dichiarare in tesi):
- in addestramento le buone sono 7 volte i difetti (1123 contro 237), e le difettose vengono quasi solo da tre sessioni (11/9 blu, 11/9 verdi, 14/10): il rischio che il modello impari "che sessione è" è più alto che nella corsa finale;
- nessuna verde su bianco in addestramento (il 15/10 è nel test): sul 15/10 si misura una combinazione colore-sfondo mai vista;
- gialle rotte sul telo verde in addestramento solo 10 (31/8): sul 3/8 il problema P2 sarà al massimo;
- il 13/10 è la stessa postazione del 14/10, che è in addestramento: lì si misura "un giorno nuovo nella stessa postazione" (P4), quindi è il caso più facile del test;
- i numeri saranno peggiori di quelli della corsa finale. Non sono confrontabili con essa: la corsa finale resta la stima della generalizzazione della baseline, il test fisso serve a confrontare gli approcci tra loro.

## 3. Regole d'uso

1. Il test interno e quello esterno non si usano mai per addestrare, per scegliere soglie, epoche, modelli, filtri o prompt, né per decidere quali capsule ricontrollare.
2. Le impostazioni restano quelle della corsa finale per tutti gli approcci che le hanno (YOLO26n: 640 px, 50 epoche fisse, batch 8, AdamW automatico, stessa augmentation con hsv_h 0, last.pt; valutazione: conf 0,25, NMS agnostica 0,7, filtro 0,4, regola del bordo 0,75, una foto alla volta, abbinamento IoU ≥ 0,5).
3. Se un approccio nuovo deve scegliere qualcosa, lo sceglie con una validazione a sessione esclusa dentro le 8 sessioni di addestramento, mai guardando il test.
4. Durante l'addestramento di YOLO la cartella di validazione di Ultralytics punta alle foto di addestramento (serve solo come monitor; si usa sempre last.pt). Mai alle foto di test.
5. Seed 0, 1 e 2 per ogni approccio che ne dipende; si riporta ogni seed e l'insieme dei 3 modelli.
6. Tutti gli addestramenti e tutte le immagini FLUX si fanno prima della prima valutazione sul test. La valutazione sul test si fa una volta sola, alla fine, con uno script scritto prima (`script/valuta_test.py`) di cui si registra l'impronta.
7. Nessuna capsula o foto si toglie dal test dopo averne visto i risultati. Le etichette del test si fissano prima (sezione 8) e non si toccano più.
8. Il programma congelato del 28/10 si misura solo sul test esterno (i suoi numeri sono già noti dal 30/10). Sul test interno non si può usare: è addestrato anche su quelle sessioni.

## 4. Modelli già esistenti: quali si possono riusare

| Modello | Addestrato su | Sul test fisso |
|---|---|---|
| YOLO26n della corsa finale (sess_*, final_all) | sessioni che comprendono il test interno | **No**: si riaddestra |
| feature + LR (`classifier.joblib`) | tutto il verde, compresi 3/8 e 8/9 | **No**: si riaddestra |
| CNN da zero, CenterNet-lite | verde, compreso il test | **No**: si riaddestrano |
| U-Net della bolla (`bolla_unet.pt`) | 174 bolle del 28/7 | **Sì** (non ha mai visto il 3/8) |
| YOLO26n-seg `finale_174` | 174 bolle del 28/7 | **Sì** |
| YOLO26n-seg `tutte_349` (nel programma) | bolle del 28/7 e di 2 foto del 31/8 | **Sì** (secondario) |
| Retta del peso | 28/7 | **Sì**, ricalcolata per ogni misura della bolla (sezione 5.4) |

## 5. I pezzi e gli approcci da confrontare

Lista chiusa: un approccio che non è qui entra solo con una modifica datata in fondo, prima delle valutazioni.

Ogni pezzo si misura su due livelli:
- **livello 1, ingressi perfetti**: riquadri veri, stato vero, bolla disegnata a mano. Confronta le tecnologie di un pezzo e nient'altro;
- **livello 2, catena**: ogni pezzo riceve l'uscita del pezzo prima. Misura quanto gli errori si sommano.

### 5.1 Riconoscimento (domanda D1)

| Sigla | Approccio | Addestramento |
|---|---|---|
| R-YOLO | YOLO26n rifinito da COCO, post-elaborazione v3 (baseline) | 103 foto di addestramento, 3 seed |
| R-CN | CenterNet-lite da zero (0,89 M parametri, come la prova 1) | stesse foto, 3 seed; unica modifica: l'ingresso si divide per la mediana per canale di tutta la foto, invece che per il colore del telo verde, perché ora ci sono due sfondi. Stessi filtri di R-YOLO (filtro 0,4, regola del bordo 0,75) |
| R-0 | YOLO26n con i soli pesi COCO | nessun addestramento: punto zero, solo riportato |

### 5.2 Classificazione dello stato (domanda D2)

| Sigla | Approccio | Addestramento |
|---|---|---|
| C-YOLO | la classe di YOLO (R-YOLO), un solo passaggio (baseline) | come R-YOLO |
| C-LR | 110 feature (prova 2) + regressione logistica, C 0,3, classi bilanciate | ritagli dei riquadri veri delle foto di addestramento; deterministica, una sola corsa |
| C-CNN0 | CNN da zero sui ritagli 64×64 (prova 3) | come C-LR, 3 seed |
| C-CNNp | YOLO26n-cls preaddestrato su ImageNet, rifinito sui ritagli; se non disponibile in Ultralytics 8.4.175, ResNet-18 di torchvision preaddestrata su ImageNet (la scelta dipende solo dalla disponibilità) | come C-LR, 3 seed; ritagli quadrati con margine del 10%, 224 px, 30 epoche fisse, ribaltamenti e variazioni di luminosità e saturazione come YOLO, last |

- Livello 1: C-LR, C-CNN0 e C-CNNp sui riquadri veri del test. C-YOLO non può lavorare su riquadri dati: si valuta sui suoi riquadri abbinati a quelli veri (IoU ≥ 0,5), come l'ibrido del 13/10. Le capsule non trovate si contano a parte.
- Livello 2: tutti sui riquadri di R-YOLO (insieme dei 3 modelli).
- Decisione: per tutti il punteggio di difetto p = (rotta + vuota) / somma dei tre punteggi, soglia 0,5; si riportano anche la decisione a tre vie (0,1-0,9) e l'insieme dei 3 seed.

### 5.3 Segmentazione della bolla (domanda D5)

Test: le 84 gialle buone del 3/8, con la bolla disegnata a mano da Andrea (sezione 9).

| Sigla | Approccio |
|---|---|
| B-HOUGH | cerchio di Hough con CLAHE (bolla2.py del 13/10, parametri invariati) |
| B-UNET | U-Net del 14/10 (bolla_unet.pt) |
| B-SEG | YOLO26n-seg finale_174 (baseline); tutte_349 riportato a parte |
| B-MANO | il disegno a mano: è il riferimento; la ripetibilità del 16/10 (0,028 g) dà il tetto |

Livello 1 sui riquadri veri, livello 2 sui riquadri di R-YOLO.

### 5.4 Peso (domanda D6), solo gialle

Taratura sul 28/7, test sulle 84 gialle buone pesate del 3/8. Per ogni misura della bolla (B-MANO, B-HOUGH, B-UNET, B-SEG) e ogni fonte dei riquadri (veri, R-YOLO) la retta si ricalcola sul 28/7 con la stessa misura e la stessa fonte, come fa il programma.

| Sigla | Approccio |
|---|---|
| P-RETTA | peso = a + b × raggio della bolla / scala della foto (baseline) |
| P-AREA | peso = a + b × bolla² (altezza costante) |
| P-ESP | peso = a + b × bolla^k, con k stimato sul 28/7 |
| P-ARIA | classi di aria sui terzili del lotto; soglie fisse dal 28/7 come secondario |
| P-RIT3 | P-RETTA con l'intercetta ritarata da 3 capsule pesate del 3/8 (2000 estrazioni, le 3 escluse dal conteggio) |
| P-SENZA | caratteristiche del detector + modello lineare, senza bolla (come la prova del 29/10) |

Termini di confronto: il peso medio del 28/7 e, per P-RIT3, la media delle stesse 3 capsule pesate.

### 5.5 Catene complete (livello 2)

| Sigla | Catena |
|---|---|
| K1 | R-YOLO → C-YOLO → B-SEG → P-RETTA e P-ARIA (la baseline) |
| K2 | R-CN → C-LR → B-HOUGH → P-RETTA (la catena "classica") |
| K3 | il pezzo migliore del livello 1 per ogni fase: **esplorativa**, perché è scelta guardando il test; si riporta separata e non regge nessuna conclusione |

## 6. Metriche e regole di decisione

Tutte calcolate da `script/valuta_test.py`, sullo stesso test, una volta.

| Pezzo | Misura principale | Altre misure riportate |
|---|---|---|
| Riconoscimento | errori di conteggio totali = capsule non trovate + riquadri in più | foto con conteggio esatto, IoU mediana con i riquadri veri, per sessione |
| Classificazione | AUC del punteggio di difetto dentro ogni sessione del test, media delle 5 sessioni | rotte perse, vuote perse, buone scartate a 0,5; decisione a tre vie; per sessione; 15/10 per luce; scambi rotta ↔ vuota |
| Bolla | errore medio del peso sul 3/8 con P-RETTA | IoU mediana e correlazione del raggio con il disegno a mano |
| Peso | errore medio assoluto sulle 84 gialle buone del 3/8 | AUC delle sottopeso, scarto medio, sottopeso finite in "molta aria", R² |

**Regola di dominanza dei seed** (riconoscimento e classificazione): X è migliore di Y se tutti e 3 i seed di X hanno la misura principale migliore di tutti e 3 i seed di Y. Se X non ha seed (C-LR), è migliore se batte tutti e 3 i seed di Y, peggiore se tutti e 3 battono X. Altrimenti "non distinguibile" e si tiene l'approccio più semplice. Se due approcci sono uguali, i 3 seed di uno finiscono tutti sopra quelli dell'altro con probabilità 1 su 20. Accanto si riporta il confronto appaiato capsula per capsula (McNemar) sulle decisioni degli insiemi a 0,5.

**Bolla e peso** (dipendono poco dal seed): "alla pari" se l'errore medio differisce di meno di 0,01 g (i pesi sono registrati a 0,05 g) e l'AUC delle sottopeso di meno di 0,05 (sul 3/8 le sottopeso sono 19); altrimenti vince l'errore più basso. Intervallo di confidenza dell'errore con bootstrap per capsula.

**Incertezza**: intervallo di Wilson per le proporzioni, intervallo tra i seed, bootstrap per foto dentro ogni sessione. Con 5 sessioni un bootstrap per sessione non è informativo e non si usa.

Le misure non decidono il sistema da consegnare (è già il programma congelato): decidono cosa dice la tesi sui confronti.

## 7. FLUX

Modello: FLUX.1 Kontext dev, come il 28-30/10, uscita alla stessa misura dell'ingresso. Le correzioni del 28/10 (misura di uscita, prompt, filtro) restano.

### 7.1 FLUX in addestramento (domanda D3)

Le foto da trasformare vengono **solo** dalle sessioni di addestramento. FLUX non vede mai le foto del test. Le condizioni si descrivono a parole qui, senza ricavarle dalle foto di test; i prompt esatti vanno in `flux/prompt_flux.txt` prima di generare.

| Gruppo | Foto di partenza (addestramento) | Trasformazione | Problema del test a cui punta |
|---|---|---|---|
| G1 | 14/10 gialle (11 foto, 32 buone e 42 rotte vere) | portate sul telo verde | 3/8: gialle rotte sul verde (P2) |
| G2 | 27/7 verdi (24) e 11/9 verdi (5) | portate sul bianco, ognuna con tre luci: calda, neutra, fredda | 15/10: verdi su bianco, luce (P1, P3) |
| G3 | 27/7 verdi (24) e 11/9 verdi (5) | sul telo verde, con luce calda e luce fredda | 8/9 verdi: luce (P7) |

Circa 156 immagini prima del filtro. Le etichette sono quelle della foto di partenza: FLUX cambia sfondo o luce, non crea difetti nuovi.

- **Filtro** (come il 28/10): si tiene un'immagine solo se in ogni posizione vera si ritrova una capsula e non ne compaiono altre. Nessun filtro basato sullo stato predetto da un modello.
- **Controllo dello stato**: 100 capsule a caso tra le immagini accettate, ritagliate e giudicate da Andrea alla cieca (b / r / v / dubbia). Si riporta la quota di capsule il cui stato non corrisponde all'etichetta: è il rumore di etichetta aggiunto. Il controllo non toglie immagini.
- **Configurazioni** (R-YOLO con C-YOLO, 3 seed ciascuna, stesse impostazioni):

| Sigla | Addestramento |
|---|---|
| A | solo originali (coincide con R-YOLO: stessi modelli) |
| B | originali + copie identiche delle foto di partenza, tante quante le immagini FLUX accettate (controllo del numero di passi) |
| C | originali + trasformazioni classiche delle stesse foto di partenza: sfondo sostituito con maschera (G1, G2) e cambio di temperatura del colore (G2, G3) |
| D | originali + immagini FLUX accettate |

- **Regola**: D aiuta se batte A con la regola di dominanza dei seed sull'AUC media del test interno e le buone scartate a 0,5 non salgono di più di 10 (media dei seed); D dà qualcosa in più del metodo classico se batte anche C con la stessa regola. Si riportano sempre gli effetti sulle sessioni a cui punta ogni gruppo (3/8, 15/10, 8/9 verdi) e sul test esterno, ma la decisione si prende sul totale del test interno. Il risultato si riporta qualunque sia, anche se FLUX peggiora.

### 7.2 Prove di robustezza (domanda D7)

Sulle foto del test interno, con i modelli A (3 seed). Sono misure, non decisioni: nessuna soglia o modello cambia in base a queste.

| Sigla | Foto | Trasformazione classica (esatta) | Trasformazione FLUX | Domanda |
|---|---|---|---|---|
| T1 | 15/10 (22) | guadagno dei canali rosso e blu (1 + 0,08k, 1 − 0,08k) con k = −2, −1, 0, +1, +2 | luce calda, neutra, fredda | il punteggio di difetto segue la luce? (prova causale di P1) |
| T2 | 13/10 (11) | macchie di liquido ritagliate dal 14/10 incollate accanto alle buone | togliere la pozza attorno alle rotte; aggiungere macchie accanto alle buone | il modello guarda la capsula o la pozza? |
| T3 | 3/8 (15) | sfondo sostituito con bianco tramite maschera | portate sul bianco | il 3/8 si sbaglia per il contesto o per la forma del difetto? |
| T4 | tutto il test interno | sfocatura gaussiana (σ 1, 2, 4 px a 640 px), rumore gaussiano (σ 5, 10, 20), JPEG (qualità 50, 30, 10), luminosità (±20%, ±40%) | - | dove il sistema cede |

- Misure: capsule non trovate, rotte perse, buone scartate, AUC, spostamento della mediana del punteggio di difetto di buone e rotte rispetto alla foto originale.
- Controllo dello stato sulle foto FLUX di T1-T3: 100 capsule a caso per prova, alla cieca, come in 7.1. Risultati su tutte le capsule e, come controllo, sulle sole capsule confermate.

## 8. Etichette del test: ricontrollo alla cieca

Prima di qualsiasi valutazione sul test, e prima di vedere qualsiasi uscita dei modelli nuovi.

- **Campione**: 160 capsule del test interno estratte a caso (seed 20261104), stratificate per sessione e stato in proporzione, almeno 5 per ogni combinazione presente. In più, a parte, i 5 casi già corretti in P11 che cadono nel test (13/10 142004 c04 e c07, 15/10 153951 c02, 160215 c03 e 155703 c07 nella numerazione attuale).
- **Come**: ritagli con un po' di contesto, in ordine casuale, senza etichetta e senza uscite di alcun modello. Andrea scrive b / r / v / dubbia per ognuno.
- **Correzioni**: dove il giudizio è diverso dall'etichetta, Andrea guarda la foto intera. Si cambia l'etichetta solo con un'evidenza visibile. Sul bianco una rotta non diventa mai buona da sola foto, perché i tagli erano nascosti apposta: resta rotta e si segna "dubbia".
- **Uscite**: accordo per sessione e per stato (con intervallo di Wilson); `etichette_test.csv` con le eventuali correzioni e la sua impronta. Tutte le misure del test si calcolano con queste etichette e, come controllo, con quelle originali.
- Resta aperta la domanda del dossier: le etichette originali del bianco erano decise sapendo quali capsule erano state tagliate?

## 9. Bolle del 3/8

- Andrea disegna in CVAT la bolla delle 84 gialle buone del 3/8, come per il 28/7: ellisse, o poligono se irregolare; più bolle separate; casella bolla_visibile.
- Si usa il task del 3/8 già esistente in CVAT (riquadri del CSV), con le figure guida in `bolle_3-8/guida/`: le 15 foto con le 84 buone numerate, senza peso. Senza guardare le uscite dei modelli sul 3/8.
- Export "CVAT for images 1.1", importato con build_master.py come le bolle del 28/7.
- Prima di qualsiasi valutazione della bolla o del peso sul 3/8.

## 10. Cosa non si fa

- Niente scelte guardando il test (sezione 3).
- Niente nuove etichette dopo aver visto i risultati dei modelli.
- Niente modifiche al programma congelato.
- Niente sessioni di test cambiate, foto o capsule escluse dopo.
- Il registro degli esperimenti si aggiorna con una riga per ogni prova del test fisso.

## 11. Calendario (consegna degli esperimenti il 13/11)

| Giorno | Andrea | Claude |
|---|---|---|
| 5/11 | ricontrollo delle etichette (sezione 8); bolle del 3/8 (sezione 9) | pacchetto per il cluster: dataset del test fisso, R-YOLO, R-CN, classificatori sui ritagli; script di valutazione |
| 6/11 | lancio sul cluster di R-YOLO e R-CN (3 seed) e di C-CNN0, C-CNNp | prompt FLUX (prima di generare), pacchetto di generazione G1-G3 |
| 7/11 | generazione FLUX sulla L40; controllo dello stato sulle 100 capsule | trasformazioni classiche (B, C, T1-T4) |
| 8/11 | addestramenti B, C, D (9) | preparazione di T1-T3 con FLUX |
| 9-10/11 | generazione FLUX per T1-T3 | congelamento di `valuta_test.py`; valutazione unica sul test interno ed esterno |
| 11-13/11 | lettura dei risultati | catene K1-K3, tabelle, figure, registro e dossier aggiornati |

GPU stimata: YOLO 12 addestramenti da circa 8-11 minuti, CenterNet e classificatori circa 2 ore in tutto, FLUX circa 156 immagini per 7.1 e circa 120 per 7.2 sulla L40.

---

## Modifiche

### Modifica 1 – 5/11/2026, ore 12:30-12:45 (ora italiana)

**Prima** di qualsiasi generazione, addestramento o valutazione sul test fisso: nessun risultato è stato visto.
Motivo: discussione con Andrea del 5/11 e suggerimento del professore (segmentare le capsule e cambiare lo sfondo invece di generarlo). Sostituisce la sezione 7.1 e completa la 7.2. Il resto del protocollo non cambia.

**Principio.** FLUX si usa largamente contro i problemi del dataset, a scopo scientifico: non deve per forza migliorare i numeri, e il risultato si riporta comunque vada. Ogni immagine sintetica ha una gemella fatta con un metodo classico, così ogni confronto è "generativo contro classico" sulle stesse foto.

#### 7.1 bis – Immagini sintetiche per l'addestramento

Tutte partono da foto di addestramento. Piano esatto (foto, capsula, prompt, job) in `flux/flux_test_fisso/piano.csv` (seed 20261105); prompt in `prompts.py`. Impronte in fondo.

| Gruppo | Problema del dataset | FLUX | Gemella classica |
|---|---|---|---|
| G1 | gialle rotte sul telo verde: solo 10 in addestramento | le 11 foto del 14/10 portate sul telo verde, luce neutra e luce calda (22) | capsule segmentate con SAM 2 (guidato dai riquadri veri, solo la capsula, niente pozza) e incollate nella stessa posizione sul telo verde vero (foto del telo vuoto `img_20260723_164607`, regolata in luminosità) |
| G2a | nessuna verde su bianco (15/10 nel test) | le 82 foto FLUX del 28/10 che vengono da sessioni di addestramento (23/7, 24/7, 27/7, 28/7, 31/8, 11/9). Le 22 del 3/8 e dell'8/9 sono escluse | segmentazione + incollaggio sul bianco vero (foglio del 14/10 con le capsule cancellate) |
| G2b | come G2a, più nessuna variazione di luce | verdi del 27/7 e dell'11/9 portate sul bianco con luce calda e luce fredda (58) | come G2a, più temperatura del colore: calda = rosso × 1,12 e blu × 0,88; fredda = rosso × 0,88 e blu × 1,12 |
| G3 | luce che cambia (8/9 verdi, P7) | le stesse verdi sul telo verde con luce calda e fredda (58) | solo la temperatura del colore, stessi valori |
| G4 | stato legato alla sessione (24/7, 27/7, 28/7 di sole buone) e buone 7 volte i difetti | il 25% delle buone di 24/7, 27/7, 28/7 e 31/8 (258 capsule) trasformate in rotte (tutti i colori) o vuote (gialle e verdi): ritaglio centrato sulla capsula, modifica, reinserimento solo dentro un'ellisse sfumata e mai sulle altre capsule | al posto della capsula buona, una capsula vera segmentata dello stato richiesto, scalata al suo riquadro: rotte blu dall'11/9 blu, rotte verdi dall'11/9 verdi, rotte gialle dal 31/8 e poi dal 14/10, vuote dall'11/9 verdi (una vuota non ha colore riconoscibile; in addestramento non ci sono vuote gialle) |

Se tutte le modifiche di G4 passano il controllo, le difettose in addestramento salgono da 237 a 495 (di cui 79 gialle rotte sul verde in più).

**Filtro delle immagini FLUX intere** (G1, G2a, G2b, G3; uguale per R1 e R3). È la regola del 28/10, ma con il modello A seed 0 (addestrato sulle sole sessioni di addestramento del test fisso). Un'immagine si tiene se in essa il modello ritrova ogni capsula vera con IoU ≥ 0,5 e nessun riquadro in più. Le 82 di G2a si rifiltrano con lo stesso modello. Se un'immagine FLUX è scartata, si toglie anche la sua gemella classica.

**Controllo di G4, alla cieca.** Andrea giudica (b / r / v / dubbia) i ritagli di tutte le 258 capsule modificate, mescolati con 60 ritagli di capsule vere di addestramento (30 buone, 30 difettose) che fanno da esca. Una modifica si tiene solo se il giudizio coincide con lo stato richiesto. Se no, si scarta e la capsula resta buona sia nella versione FLUX sia in quella classica. La quota scartata si riporta: dice quanto FLUX sa fare difetti credibili.

**Controllo dello stato di G1-G3.** 100 capsule a caso dalle immagini FLUX accettate, alla cieca. Si riporta la quota con lo stato diverso dall'etichetta (rumore di etichetta); non toglie immagini.

#### 7.1 ter – I bracci di addestramento (sostituiscono A, B, C, D)

Cinque bracci, ognuno con 3 seed e le impostazioni di R-YOLO:

| Braccio | Addestramento |
|---|---|
| R | solo le foto reali di addestramento (coincide con R-YOLO) |
| R+COPIE | reali + N copie identiche delle foto di partenza |
| R+FLUX | reali + le N versioni FLUX |
| R+CLASSICO | reali + le N gemelle classiche |
| R+FLUX+CLASSICO | reali + N immagini: per ogni coppia una moneta (seed 20261105) sceglie la versione FLUX o quella classica |

N è il numero di coppie rimaste dopo il filtro e i controlli: uguale in tutti i bracci, quindi le differenze vengono dal contenuto e non dalla quantità. Per G4 una coppia è la foto con le sue modifiche tenute (più capsule nella stessa foto).

**Regole** (dominanza dei seed sull'AUC media del test interno; buone scartate a 0,5 non più di 10 sopra il termine di confronto, media dei seed):
- R+COPIE contro R: controllo del numero di immagini;
- R+FLUX contro R e R+CLASSICO contro R: aiutano?
- R+FLUX contro R+CLASSICO: il generativo dà qualcosa in più del classico?
- R+FLUX+CLASSICO contro il migliore dei due.

L'effetto di ogni gruppo si legge solo come indicazione sulle sessioni a cui punta: G1 → 3/8, G2 → 15/10, G3 → 8/9 verdi. Si riportano anche il test esterno e l'effetto su ogni sessione.

**Ordine** (richiesta di Andrea, 5/11):
1. si generano tutte le immagini, FLUX e classiche, e si fanno filtro e controlli;
2. si valuta sul test il braccio R (solo reali);
3. si valutano i bracci con le immagini sintetiche.

Gli addestramenti possono girare prima, ma nessun risultato sul test si guarda prima che le immagini e i controlli siano chiusi.

#### 7.2 bis – Robustezza con FLUX

Le immagini delle prove di robustezza finiscono in una cartella a parte (`uscite/robustezza`) e non entrano mai in addestramento.

| Prova | FLUX | Gemella classica | Controllo |
|---|---|---|---|
| R1 (T1) | 15/10 con luce calda, neutra e fredda (66) | guadagni dei canali con k = −2…+2 (sezione 7.2) | filtro come sopra; 50 capsule alla cieca |
| R2 (T2) | 13/10: pozza tolta attorno a ognuna delle 50 rotte, macchia aggiunta accanto a ognuna delle 42 buone. FLUX modifica solo un anello attorno alla capsula; la capsula resta identica pixel per pixel | macchie vere del 14/10 incollate accanto alle buone | niente controllo dello stato (la capsula non cambia); a occhio su 20 ritagli che la pozza sia davvero tolta o aggiunta |
| R3 (T3) | 3/8 portato sul bianco, prompt del 28/10 (15) | segmentazione + bianco vero | filtro come sopra; 50 capsule alla cieca |

#### Pacchetto e impronte (SHA-256)

Pacchetto `flux/flux_test_fisso.zip`: 6 job sulla L40, i primi quattro per l'addestramento.
- `piano.csv` efdd95f1ac6643dd4a2fd83e99c5120d1f0d7137c0ec9d148f7ca863f94947f2
- `prompts.py` 9c9f071ed832cb01df5c1009cdd38432ae12b31285c63c009b26eb9eb6d37511
- `genera.py` 6647eae789ebc12e4a3264d254dc8366ff498ef3dbb5bba4bb03fafbc6e1586b
- `componi.py` a76ee182bac33761f27efb8e2ba746fe14a8807c04159d723000ef9caa179a74
- `capsule_box.csv` 86d48054017f50d9f78e5a5b6324e75837ae209a03a9f82f69156dd687261598
- `crea_piano.py` 484b2c1b4372116cd5712ede7a0139098bf8d348b5542a9eb5cbfc9689bfbc5e

Il carico di controlli per Andrea cresce di circa 2 ore (318 ritagli di G4, 100 di G1-G3, 100 di R1 e R3, 20 di R2).

### Modifica 2 – 5/11/2026, ore 13:35 (ora italiana)

**Prima** di qualsiasi addestramento con immagini sintetiche e di qualsiasi valutazione sul test: nessun risultato visto.
- **Fondo bianco delle gemelle classiche.** Alla prima prova il foglio del 14/10 con le capsule cancellate conservava le pozze e le ombre delle capsule, cioè macchie a forma di capsula senza etichetta. Il fondo bianco ora tiene solo l'andamento della luce del foglio vero (filtro mediano largo), più una grana leggera. Vale per G2a, G2b e R3.
- **Gemelle classiche fatte** (309 immagini): G1 22, G2a 82, G2b 58, G3 58, G4 74 foto (258 capsule), R3 15. Le maschere sono di SAM 2: 1605 capsule, 2 dubbie sostituite dall'ellisse del riquadro.
- **Donatori di G4.** Gialle rotte: 20 dal 31/8 e 59 dal 14/10, in ordine fisso. Tutte le altre: dall'11/9.
- **R2 classico non ancora fatto** (macchie del 14/10 incollate): resta da preparare prima della valutazione. Le trasformazioni classiche di R1 (guadagni dei canali) e di T4 si applicano al momento della valutazione.

### Modifica 3 – 5/11/2026, ore 14:45 (ora italiana)

**Prima** di qualsiasi valutazione sul test: dettagli di attuazione dei pezzi (sezione 5) e della valutazione (sezione 6). Nessun numero sul test è stato calcolato.
- **R-CN.** Il modello lavora a 168×224 in verticale, quindi le foto orizzontali (14/10, e al test eventuali altre) si ruotano di 90 gradi in verticale e i riquadri si riportano indietro. Le foto del telo vuoto e quella senza stato restano escluse, come per YOLO. Ingresso diviso per la mediana per canale della foto × 0,5. 45 epoche, soglia 0,30, stessi filtri di R-YOLO (0,4 e bordo 0,75). L'insieme dei 3 seed usa la fusione del programma, con soglia 0,30.
- **C-CNNp = YOLO26n-cls** preaddestrato su ImageNet (disponibile in Ultralytics 8.4.175: il ripiego su ResNet-18 non serve). Ritagli quadrati 224 px con lato 1,2 × il lato maggiore del riquadro, 30 epoche, batch 32, ribaltamenti, hsv_s 0,4 e hsv_v 0,3, hsv_h 0, niente cancellature casuali né autoaugment, val=False, last.pt. Addestrato su CPU nell'ambiente di Claude.
- **C-LR e C-CNN0** come le prove 2 e 3 (features.py, cls_cnn.py invariati), sulle 1360 capsule delle 103 foto di addestramento. C-CNN0 22 epoche, 3 seed; C-LR deterministica.
- **Riferimento del test esterno.** Il 30/10 non ha riquadri disegnati a mano: i riquadri veri sono quelli del programma congelato (174 su 174, nessuno in più), con lo stato del foglio cieco (`prova_finale_abbinate.csv`). Lo si dichiara: sul test esterno il riconoscimento è misurato rispetto ai riquadri del programma.
- **Luce del 15/10** nell'ordine delle foto: prime 4 calda, 7 neutra, ultime 11 fredda (come nel dossier).
- **Script.** `pezzi/predici_test.py` (predizioni) e `pezzi/valuta_test.py` (metriche e confronti), collaudati solo su foto di addestramento. Le impronte si registrano prima di lanciarli sul test.

### Modifica 4 – 7/11/2026, ore 10:05 (ora italiana)

**Prima** di qualsiasi addestramento con immagini sintetiche e di qualsiasi valutazione sul test: nessun numero sul test è stato calcolato. Le decisioni seguono soltanto dall'aspetto delle immagini FLUX generate il 5-6/11.

- **G2b e G3 si rigenerano con prompt nuovi.** Con i prompt del 5/11 FLUX ha cambiato il colore del liquido delle verdi in tutte le 116 immagini: ambra con la luce calda, azzurro con la fredda. Sul telo verde le verdi sono quasi trasparenti, quindi FLUX doveva indovinare il colore del liquido. La misura della tinta non serve a giudicarlo, perché con capsule trasparenti è confusa dal cambio di sfondo: si giudica a occhio. I prompt nuovi (chiavi `*_v2` in `flux_v2/prompts.py`) scrivono il colore del liquido, "verde menta chiaro", che Andrea ha confermato dalla conoscenza del prodotto e non dalle foto di test. Chiedono inoltre una luce moderata, descritta dal suo effetto sullo sfondo, e usano solo frasi positive. Il testo è stato mostrato ad Andrea in italiano e approvato; a FLUX va in inglese. Gli altri parametri restano quelli del 5/11 (28 passi, guida 2,5, seed 0) e le foto sono le stesse 29.
- **Prova pilota prima delle 116 immagini.** 16 immagini: 4 foto (2 del 27/7, 2 dell'11/9, seed 20261107) × 4 varianti. Il criterio è scritto prima di generarle in `flux_v2/CRITERIO_PILOTA.txt`. Andrea giudica ogni immagine con tre sì/no: colore del liquido credibile, cambio avvenuto e plausibile, nessuna capsula alterata. Si va avanti se almeno 3 immagini su 4 passano in ogni variante. Altrimenti G2b e G3 escono dai bracci, senza altri giri di prompt. Le immagini della pilota non entrano mai in addestramento.
- **Le vecchie G2b e G3** (prompt del 5/11) escono dalle coppie in ogni caso. Restano archiviate in `flux/uscite_flux.zip` e si citano nella tesi come limite di FLUX. Le nuove passano dallo stesso filtro (`filtra_tf.py`) e dallo stesso controllo a campione delle intere. Le gemelle classiche di G2b e G3 non cambiano.
- **Calcolo.** La pilota resta sulla L40: FLUX Kontext in bf16 non sta su GPU sotto i 32 GB, e con una versione quantizzata le immagini della pilota non predirebbero quelle della L40. Il job si ferma da solo su GPU più piccole.
- **R2, luminosità accordata.** Nei ritagli "pozza tolta" FLUX schiarisce tutta la superficie, con guadagni da 0,64 a 0,76 sulla foto del 13/10 controllata. Incollato sull'originale, l'anello creava un alone bianco con il riquadro della capsula grigio. `componi.py` v2, con l'opzione `--accorda`, moltiplica il ritaglio FLUX per un guadagno per canale. Il guadagno è stimato come rapporto delle mediane fuori dalla maschera, dove FLUX non doveva cambiare nulla, escludendo tutti i riquadri delle capsule. Per R2 la composizione si fa con `--accorda`. Per G4 non si usa: sul telo verde non si vede alone, e le 74 foto già composte restano come sono.
- **Limite dichiarato di R2.** La capsula resta identica dentro l'ellisse del suo riquadro (k_in 1,02), quindi la parte di pozza che cade dentro il riquadro resta. "Pozza tolta" vuol dire pozza tolta fuori dal riquadro. Il controllo a occhio dei 20 ritagli lo valuta così.

Pacchetto `flux_v2/flux_v2_test_fisso.zip` (impronte in `impronte.txt`).

### Modifica 5 – 9/11/2026, ore 11:15 (ora italiana)

**Prima** del giudizio di Andrea sulla pilota, prima dei controlli alla cieca e di qualsiasi valutazione sul test: nessun numero sul test è stato calcolato.
- **Lettera "x" nei controlli alla cieca** (approvata da Andrea il 9/11, prima di iniziare). Oltre a b/r/v/d, x vuol dire "immagine non credibile" (artefatto evidente, liquido o schizzo finto, capsula deformata), qualunque sia lo stato. Una modifica di G4 si tiene se lo stato giudicato è quello richiesto e non c'è x. Sulle esche, x e gli stati sbagliati misurano quanto è severo il giudizio anche su capsule vere. I controlli li fa tutti Andrea, a mano.
- **Le 116 immagini v2 si mettono in coda prima del giudizio sulla pilota**, per non perdere ore di coda: l'accesso alla GPU finisce il 13/11. La regola di decisione non cambia. Le immagini dei job 8 e 9 si usano solo se la pilota passa il criterio; altrimenti si scartano senza guardarle oltre.
- **Le 3 foto dell'11/9 con capsule vuote** (101919, 102247, 102508; 75 capsule) non possono avere il prompt `*_v2`, che dice che le capsule contengono un liquido verde menta: riempirebbe capsule etichettate vuote. È stato notato guardando le 16 immagini della pilota, che non contiene foto di vuote (le 4 foto estratte sono 2 di buone del 27/7 e 2 di rotte dell'11/9). Per queste 3 foto ci sono prompt a parte, `*_v2_vuota`: capsule vuote, solo film trasparente spiegazzato senza liquido. Le genera il job 10, 12 immagini (`piano_v2_vuote.csv`). Le loro immagini dei job 8 e 9 si scartano. Le 12 immagini non hanno pilota: si guardano tutte, una per una, con le stesse tre domande, ed entra solo un'immagine con tre sì.
- **Domanda (c) della pilota precisata**: tra le alterazioni delle capsule rientra il cambio di stato visibile (una rotta che sembra intera).

Pacchetto di aggiornamento `flux_v2/flux_v2_agg.zip` (impronte in `impronte.txt`).

### Modifica 6 – 9/11/2026, ore 11:40 (ora italiana)

**Prima** del giudizio sulla pilota, dei controlli alla cieca e di qualsiasi valutazione sul test: nessun numero sul test è stato calcolato.
- **Esposizione delle immagini FLUX sul bianco.** Andrea ha trovato le G2b v2 "molto chiare" e ha chiesto se si potesse aumentare il contrasto. La misura dice un'altra cosa. Lo sfondo ha L* 93-96 nelle G2b v2 e 100 (bianco pieno) nelle G2a e in R3, contro 75,7 delle foto vere del 14/10. La differenza di luminosità tra capsula e sfondo, invece, è già più alta del vero: 11-15 contro circa 2. Quindi il contrasto non si aumenta, perché insegnerebbe un caso più facile del reale. Si abbassa l'esposizione.
- `esposizione/esponi.py` applica a ogni immagine un guadagno in luce lineare, uguale sui tre canali, che porta la mediana di L* dello sfondo (fuori dai riquadri allargati di 10 px) a **75,69**. Il riferimento è la mediana delle 11 foto del 14/10 di addestramento; le sessioni bianche di test non sono usate. Si applica a G2a, G2b v2 (comprese le vuote del job 10) e R3. Non si applica a G1, G3, R1, alle gemelle classiche (il fondo bianco viene già dal 14/10 vero) e a G4.
- **Il filtro si rifà sulle immagini corrette**, perché valuta le immagini effettivamente usate: G2a 79/82 (prima 81), R3 10/15 (prima 13). G1 e R1 restano invariati. I risultati sono in `filtro_tf_v2.csv`.
- **R3_campione rifatto** dalle immagini corrette e accettate. Il foglio precedente non era ancora stato compilato.
- **La pilota si giudica con le G2b corrette.**
- **Da adattare prima dei bracci, senza cambiarne la logica:** `prepara_bracci.py` deve leggere le G2a corrette e le G2b/G3 v2. I nomi delle varianti v2 sono diversi da quelli delle gemelle classiche, che restano le stesse.

Pacchetto `esposizione_agg.zip` (impronte in `impronte.txt`).

### Modifica 7 – 9/11/2026, ore 16:45 (ora italiana)

**Prima** di qualsiasi valutazione sul test: nessun numero sul test è stato calcolato. La pilota non è ancora stata giudicata e le immagini v2 non sono ancora generate.

- **Esito di G4 FLUX** (controllo alla cieca di Andrea, `controlli_flux/G4_difetti/ESITO_G4.txt`): si tiene 1 modifica su 258 (0,4%). 215 su 258 sono state giudicate non credibili (x); 42 sono rimaste visibilmente buone, tra cui 28 delle 40 gialle "vuote". Sulle 60 esche vere: nessuna x, stato giusto in 59 su 60. Nei bracci principali G4 entra quindi con 1 sola coppia, come prevede la regola. I bracci principali misurano sfondi e luce (G1, G2, G3), non lo squilibrio tra buone e difettose.
- **FLUX è fermo.** Non ci sono altri cambi di prompt né di elaborazione. Si completa solo ciò che è già scritto: la pilota decide G2b e G3 (modifica 4), le 12 vuote si giudicano una per una (modifica 5), l'esposizione si corregge (modifica 6), poi filtro e campione G1-G3. Un insuccesso si riporta come risultato, non si corregge.
- **Limiti dichiarati.**
  1. Il braccio R+FLUX usa "FLUX curato": prompt rivisti dopo un primo tentativo, esposizione corretta, selezione umana. Non FLUX usato così com'è. Il primo tentativo (la ricolorazione delle verdi) si riporta.
  2. FLUX ha avuto due giri di correzione, il metodo classico uno (modifica 2). Un vantaggio di R+FLUX su R+CLASSICO va letto anche alla luce di questa asimmetria.
- **Braccio esplorativo B** (`esplorativo/`), senza appaiamento con FLUX, 3 seed ciascuno, stesse impostazioni di R:
  - `R+G4CL` = le 103 foto reali + le 74 foto di G4 classico con tutte le 258 modifiche (difetti veri incollati), ridotte a metà;
  - `R+COPIE74` = le 103 foto reali + le stesse 74 foto originali copiate, come controllo del numero di immagini.
  - **Regole**, le stesse dei bracci principali (sezione 7.1 ter): dominanza dei seed sull'AUC media del test interno, buone scartate non più di 10 sopra il termine di confronto, McNemar esatto a contorno. Confronti: R+G4CL contro R+COPIE74 (effetto del contenuto, il confronto principale del braccio B); R+COPIE74 contro R (effetto del numero); R+G4CL contro R. Si riportano anche le sessioni di test con più difettose e il test esterno.
  - Il braccio B è **esplorativo**: non entra nel confronto FLUX contro classico, e un suo risultato positivo non si estende ai difetti generati.
- **Campione alla cieca del G4 classico**: 50 capsule modificate e 25 esche vere, mai viste prima; ritaglio e lettere identici a G4 (`controlli_flux/G4_classico_campione`). Serve solo a riportare la credibilità dei difetti incollati accanto a quella di FLUX e **non filtra niente**: il braccio B usa tutte le 258 modifiche. I donatori coprono quasi tutte le difettose vere di addestramento, quindi una capsula donatrice può comparire sia nella sua foto vera sia incollata altrove. Lo si dichiara.
- **Generatore addestrato sui difetti veri** (DefectFill o un metodo analogo): se ne farà una prova solo se l'accesso alla GPU sarà esteso al 20/11. In quel caso sarà una prova esplorativa a parte, con le sue regole scritte in una modifica separata prima di generare qualsiasi immagine. Altrimenti resta uno sviluppo futuro della tesi.

Pacchetti `esplorativo/esplorativo_test_fisso.zip` e `controlli_flux/G4_classico_campione` (impronte in `impronte.txt`).

### Modifica 8 – 10/11/2026, ore 10:20 (ora italiana)

**Prima** di qualsiasi valutazione sul test: nessun numero sul test è stato calcolato. La modifica nasce dall'esito dei controlli alla cieca del 9/11 (`controlli_flux/ESITO_controlli_9-11.txt`).

- **Pilota v2**: 16 immagini su 16 con tre sì. Via libera alle immagini dei job 8 e 9 (G2b e G3 v2), secondo il criterio della modifica 4. Le 3 foto con capsule vuote seguono la modifica 5.
- **R3 (prova di robustezza T3, 3/8 portato sul bianco da FLUX).** Nel campione alla cieca nessuna delle 15 rotte è riconoscibile come rotta: 12 non credibili, 2 sembrano buone, 1 vuota (quota di rotte riconoscibili 0%, IC 95% 0-20%). Le buone restano credibili (18 su 19) e le vuote in gran parte (12 su 16). Da qui:
  1. in R3 si misurano **riconoscimento e conteggio su tutte le capsule**;
  2. per lo **stato** si misurano solo le **buone** (buone scartate) e le **vuote** (vuote riconosciute, e AUC buone contro vuote). Le rotte di R3 escono dalla metrica dello stato;
  3. il confronto con il 3/8 originale si fa **sullo stesso insieme di capsule**: per lo stato, buone e vuote del 3/8 originale soltanto. Le AUC calcolate su insiemi diversi non sono confrontabili.
  - Si dichiara nella tesi: R3 non misura le rotte, perché FLUX le rende irriconoscibili anche a un osservatore umano. La robustezza delle rotte allo sfondo bianco si legge sul 13/10, foto vere sul bianco nel test interno.
- **R1** (nessuna x, stato riconosciuto 47 su 50) e **R2** restano come sono.
- **G4 classico, campione**: 36 su 50 modifiche credibili e con lo stato giusto (72%), contro 1 su 258 di FLUX. Si riporta, non filtra niente (modifica 7).
- Lo script di valutazione applicherà il punto 3 con un filtro per stato. La sua impronta si registra prima di lanciarlo sul test, come per tutti gli script finali.

### Modifica 9 – 10/11/2026, ore 11:45 (ora italiana)

**Prima** di generare qualsiasi immagine con DefectFill e prima di qualsiasi valutazione sul test: nessun numero sul test è stato calcolato.

**Prova esplorativa DefectFill** (`defectfill/df_test_fisso`). Un generatore che impara i difetti da capsule vere, dopo che FLUX ha fallito su G4 (1 modifica credibile su 258).

- **Metodo.** Reimplementazione di DefectFill (Song et al., CVPR 2025): il codice originale non è pubblico. Dall'articolo:
  - Stable Diffusion 2 inpainting;
  - LoRA rango 8, alpha 16, dropout 0,1, sugli strati di attenzione della UNet e sul codificatore del testo;
  - lr 2e-4 (UNet) e 4e-5 (testo), 100 passi di riscaldamento, 2000 passi, batch 4;
  - perdite 0,5 L_def + 0,2 L_obj + 0,05 L_attn, alfa 0,3;
  - generazione DDIM a 50 passi; 8 candidati per capsula, tenuto quello con LPIPS più alto nella maschera.

  Scelte nostre, dichiarate:
  - 512 px; batch 4 come 1 × 4 accumuli;
  - 30 riquadri casuali di lato 3-20% per L_obj; parola nuova "sks";
  - prompt "A photo of sks" e "A detergent pod with sks"; guida 7,5; semi 0-7.
- **Dati** (`prepara_df.py`), solo dalle sessioni di addestramento:

  | Tipo | Riferimenti veri | Usato per |
  |---|---|---|
  | blu_rotta | 60 (11/9) | blu rotte |
  | verde_rotta | 50 (11/9) | verdi rotte |
  | verde_vuota | 75 (11/9) | verdi vuote e gialle vuote |
  | gialla_rotta | 10 (31/8, verde) + 42 (14/10, bianco) | gialle rotte |

  Nessuna gialla vuota vera è in addestramento: le gialle vuote si fanno con il modello delle verdi vuote, come per i donatori del G4 classico. Bersagli: le stesse 258 capsule di G4, con lo stesso ritaglio (verificato identico per tutte le 258) e la stessa composizione (`componi.py` del 5/11, senza `--accorda`). Maschera: ellisse del riquadro allargata (rotta 1,35, vuota 1,15) unita alla maschera SAM 2 dilatata, senza le altre capsule.
- **Nessuna messa a punto.** Si fa un solo giro con queste impostazioni. La prova breve (20 passi, 2 capsule) serve solo a misurare tempi e memoria: le sue immagini non si guardano per scegliere niente e non si usano. Se un job cade per motivi tecnici si rilancia identico. Un esito scarso si riporta così com'è.
- **Controllo alla cieca** (`prepara_controlli_df.py`), identico a G4: tutte le capsule modificate più 60 esche vere mai viste (30 buone, 26 rotte, 4 vuote), lettere b, r, v, d, x. Una modifica si tiene se lo stato è quello richiesto e non c'è x. Le capsule scartate restano buone.
- **Bracci** (`prepara_bracci_df.py`), 3 seed ciascuno, impostazioni di R:
  - `R+DF` = 103 reali + le 74 foto di G4 con le sole modifiche DefectFill tenute;
  - se le modifiche tenute sono **meno di 200**, anche `R+G4CLK` = 103 reali + le stesse 74 foto con il metodo classico sulle **stesse capsule tenute** (stesso elenco di esclusioni).
  - Confronti, con le regole dei bracci (dominanza dei seed sull'AUC media del test interno, buone scartate non più di 10 sopra, McNemar):
    - R+DF contro R+COPIE74;
    - se esiste, R+DF contro R+G4CLK (generatore contro copia-incolla a parità di capsule: è il confronto principale);
    - altrimenti R+DF contro R+G4CL, con la differenza nel numero di difetti dichiarata.
  - Esplorativo: non cambia le conclusioni dei bracci principali.
- **Si riporta anche** la quota di modifiche credibili, accanto a FLUX (0,4%) e al G4 classico (72% sul campione).
- **Condizione di tempo.** La modifica 7 legava questa prova alla proroga della GPU al 20/11, perché si stimava che non ci stesse prima. Con l'addestramento sulle 2080 Ti (4 tipi in parallelo) potrebbe starci anche entro il 13/11. Si procede finché c'è tempo GPU, entro il 13/11 o con la proroga. Se non si arriva ai bracci, si riportano solo le immagini e il controllo alla cieca.

Pacchetto `defectfill/df_test_fisso.zip` (impronte in `impronte.txt`).

### Modifica 10 – 10/11/2026, ore 13:25 (ora italiana): nota tecnica sulla prova DefectFill

Prima di generare qualsiasi immagine. Il repository ufficiale `stabilityai/stable-diffusion-2-inpainting` non esiste più su Hugging Face: risponde 404, come gli altri modelli SD 2 di Stability AI, segnalato da novembre 2025. Si usa la copia `sd2-community/stable-diffusion-2-inpainting`, dichiarata come mirror del modello deprecato, non affiliata a Stability AI, con licenza openrail++. Non si può verificare che i pesi siano identici all'originale: lo si dichiara. Le impronte SHA-256 dei pesi scaricati si registrano in `impronte.txt` prima del collaudo. Cambia solo `prepara_cluster.sh`, cioè il nome del repository e l'esclusione dei file non necessari. Nient'altro della modifica 9 cambia.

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

### Modifica 13 – 21/11/2026, ore 18:00 (ora italiana): tre colonne in più nella griglia (R+G4CL, R+G4CLK, R+COPIE)

**Decisione di Andrea del 21/11.** Si aggiungono alla griglia della seconda fase tre dataset già usati per C-YOLO nella prima fase. La griglia passa da 4 × 6 a **4 × 9**. Questa modifica è scritta **prima** di addestrare i classificatori su questi dataset e prima di vederne qualsiasi risultato.

**Perché, e cosa si sapeva già.** La decisione viene **dopo** aver visto la griglia 4 × 6 (17/11) e i risultati di C-YOLO della prima fase (13/11). La si dichiara come analisi aggiunta, non come parte del piano della seconda fase. Il motivo è la completezza, non un risultato:
- la griglia conteneva R+DF ma non il suo confronto alla pari, R+G4CLK (stesse 135 capsule, metodo classico). Senza R+G4CLK la griglia dice se DefectFill aiuta rispetto a R, non se fa meglio del copia-incolla;
- R+G4CL (tutti i 258 difetti classici) era un braccio della prima fase rimasto fuori;
- R+COPIE (le stesse foto copiate, senza modifiche) è il controllo di quantità dei bracci principali ed era rimasto fuori dalla griglia.

**I vincoli della modifica 12 valgono tutti:** nessuna impostazione dei modelli cambia; le immagini sono quelle già generate e filtrate prima del 13/11; ogni casella si addestra e si valuta una volta sola e si riportano tutte.

**I dataset**, definiti dalle liste già registrate:
- **R+G4CL**: 103 foto reali + le 74 foto di G4 con tutti i 258 difetti classici (`esplorativo_test_fisso/bracci_esplorativo/bracci.json`);
- **R+G4CLK**: 103 foto reali + le 74 foto di G4 con il metodo classico sulle stesse 135 capsule di R+DF (`bracci_df/bracci.json`);
- **R+COPIE**: 103 foto reali + 210 copie identiche di foto reali (le 95 foto di partenza dei bracci principali, ripetute come in R+FLUX) (`bracci_principali/bracci/bracci.json`). Per i classificatori una copia vuol dire ripetere i ritagli veri delle capsule di quella foto (dal file del 5/11), tante volte quante compare nella lista: è esattamente ciò che ha visto C-YOLO.

**Come si addestra.**
- **C-YOLO**: nessun addestramento. Le caselle sono i modelli della prima fase (già valutati il 13/11), riportati nella griglia.
- **C-LR, C-CNN0, C-CNNp**: ritagli e impostazioni identici alla modifica 12 (stesse funzioni di `ritagli_sf.py` e `addestra_sf_locale.py`, `addestra_cls.py` invariato), 3 seed per C-CNN0 e C-CNNp, una corsa per C-LR.
- **Cambio di macchina per C-CNNp.** L'accesso a giano è finito il 20/11: C-CNNp si addestra su **CPU** nell'ambiente di Claude, come la casella R del 5/11. Il controllo della modifica 12 ha già mostrato che CPU e GPU danno risultati non distinguibili su R (AUC media 0,970 su CPU contro 0,967 su GPU). Le colonne nuove di C-CNNp vanno confrontate con questa avvertenza rispetto alle colonne della modifica 12, addestrate su GPU.

**Come si valuta.** Stesso test interno ed esterno, livello 1, stesse misure e stesso codice (`predici_test.py`, `valuta_test.py`, `unisci_sf.py` invariati). Confronti fissati ora, per ognuno dei 3 classificatori (regola di dominanza dei seed, McNemar a contorno; per C-YOLO si riportano gli esiti della prima fase):
1. R+G4CL, R+G4CLK, R+COPIE contro R dello stesso modello;
2. **R+DF contro R+G4CLK**: il confronto principale dell'aggiunta (generatore contro copia-incolla, a parità di capsule);
3. R+FLUX contro R+COPIE e R+CLASSICO contro R+COPIE: le immagini modificate fanno meglio delle stesse foto ripetute?

Sono 18 confronti nuovi. Vale la lettura per tendenze della modifica 12: conta solo un effetto nella stessa direzione in più modelli, che non si rovescia sul test esterno.

**Limiti dichiarati fin d'ora.**
- R+COPIE ha 210 immagini aggiunte: è il controllo dei bracci principali, non di R+G4CL e R+G4CLK (74 foto). Il controllo alla pari di questi sarebbe R+COPIE74, che non si aggiunge. R+G4CL e R+G4CLK si confrontano quindi solo con R e tra loro.
- C-CNN0 dipende dal telo verde (modifica 11).

**File.** Tutto in `test_fisso/seconda_fase/aggiunta13/`; nessun file della modifica 12 cambia. Le impronte degli script nuovi si registrano prima della valutazione.

**Esecuzione (22/11).** C-LR e C-CNN0 addestrati il 21/11; C-CNNp su CPU il 21-22/11. Tre addestramenti di C-CNNp (R+G4CL seed 0, R+COPIE seed 0, 1, 2 in momenti diversi) sono stati interrotti dal limite di tempo della macchina: ognuno è stato rifatto da capo con lo stesso script, senza riprendere dal punto di interruzione; le corse interrotte sono conservate a parte e non usate. Prima della valutazione le impronte degli script congelati sono state ricontrollate (coincidono) e quelle di `griglia_13.py` e `lancia_valutazione_13.sh` registrate in `impronte_13.txt` (22/11, 20:05). Valutazione unica il 22/11 alle 20:05; risultati in `seconda_fase/aggiunta13/risultati/`.
