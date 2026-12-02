# Ispezione visiva di capsule di detersivo: YOLO a confronto con CenterNet, regressione logistica e CNN

Un sistema di visione artificiale che, da una sola foto dall'alto, **conta le capsule di detersivo, riconosce quelle difettose (rotte o vuote) e ne stima il peso** dalla bolla d'aria visibile nel film. Il progetto è nato da un tirocinio in ambito industriale ed è il cuore della mia tesi magistrale.

Più che un singolo modello, il repository contiene un **confronto controllato** tra approcci diversi, condotto con regole scritte prima di vedere i risultati (il "test fisso"):

- **un modello unico contro due stadi:** YOLO26n, che trova e classifica le capsule in un solo passo, contro una pipeline rilevatore + classificatore con tre classificatori diversi: caratteristiche di colore e tessitura con regressione logistica, una CNN addestrata da zero e una CNN preaddestrata su ImageNet;
- **due rilevatori:** YOLO preaddestrato contro una CenterNet leggera addestrata da zero;
- **dati reali contro dati sintetici:** 9 dataset di addestramento, con immagini generate da **FLUX.1 Kontext**, da un metodo classico (segmentazione con **SAM 2** e copia-incolla) e da una mia reimplementazione di **DefectFill** (CVPR 2025) su Stable Diffusion 2 con LoRA;
- **misura della bolla:** cerchi di Hough contro U-Net e YOLO-seg, con una regressione dalla bolla al peso.

**Risultati principali**

| | Risultato |
| --- | --- |
| Conteggio | YOLO conta esattamente 56–59 foto su 61, con 0,06 capsule di errore medio per foto |
| Difetti | AUC 0,970 (CNN preaddestrata) e 0,956 (YOLO) sul test interno; 0,919 e 0,903 su un test esterno mai visto |
| Dati sintetici | migliorano le condizioni simili all'addestramento ma non quelle nuove; il metodo classico è efficace quanto FLUX per sfondi e luci e migliore di DefectFill per i difetti |
| Peso | errore medio di 0,127 g con la bolla misurata da YOLO-seg, alla pari con la misura a mano (0,120 g) |

Il lavoro mette in luce anche i limiti del sistema, a partire dalla soglia di decisione, che va tarata per ogni condizione di luce e sfondo: sono discussi nella tesi e nei documenti in `docs/`.

**Strumenti:** Python, PyTorch, Ultralytics YOLO26, scikit-learn, OpenCV, Hugging Face diffusers e PEFT, SAM 2, addestramento su cluster GPU (SLURM).

> **English summary.** A computer vision system that counts liquid detergent pods from a single top-view photo, detects defective ones (torn or empty) and estimates their weight from the visible air bubble. Developed during an industrial internship as my master's thesis, it is built as a pre-registered comparison: one-stage YOLO26n versus two-stage pipelines (handcrafted features + logistic regression, CNN from scratch, ImageNet-pretrained CNN), pretrained YOLO versus a lightweight CenterNet trained from scratch, and real versus synthetic training data from FLUX.1 Kontext, classical SAM 2 copy-paste and my own reimplementation of DefectFill (Stable Diffusion 2 + LoRA). Best defect AUC: 0.970 on the internal test, 0.919 on an unseen external test; weight error 0.127 g. Comments and documentation are in Italian.

**Dati, foto e pesi dei modelli non sono inclusi**: le foto appartengono al contesto del tirocinio. Gli esperimenti precedenti al test fisso (ottobre 2026) non sono in questo repository.

## Struttura

### `docs/` – le regole e l'esito
| File | Contenuto |
| --- | --- |
| `PROTOCOLLO_test_fisso.md` | regole scritte prima dei risultati, con tutte le modifiche datate e motivate |
| `modifica11.md`, `modifica12.md`, `modifica13.md`, `REGOLE_seconda_fase.md` | esecuzione della valutazione unica e seconda fase (griglia 4 modelli × 9 dataset) |
| `ESITO_valutazione_finale.md` | esito della valutazione unica del 13/11 |

### `1_dataset/` – acquisizione e preparazione dei dati
| Cartella | Script |
| --- | --- |
| `etichette_e_split/` | `build_master.py` (etichette di tutte le capsule in un unico CSV), `crea_split.py` (foto in addestramento / test interno / test esterno), `make_detect_dataset.py` e `prepara_tf.py` (dataset YOLO), `prepara_materiali.py` (materiali per il ricontrollo alla cieca delle etichette e per il disegno delle bolle) |
| `dati_sintetici/flux/` | FLUX.1 Kontext: `crea_piano.py` (piano delle generazioni), `prompts.py`, `genera.py`, `componi.py` (modifiche locali sulle foto intere), `filtra_tf.py` (filtro delle immagini), `esponi.py` (correzione dell'esposizione), `prepara_controlli.py` (controlli alla cieca), `controlla_foto.py` |
| `dati_sintetici/classico/` | `segmenta.py` (maschere delle capsule con SAM 2.1), `classico.py` (gemelle classiche: capsule vere su sfondi veri, luce cambiata, difetti veri incollati), `campione_classico.py` (controllo alla cieca) |
| `dati_sintetici/defectfill/` | reimplementazione di DefectFill (Song et al., CVPR 2025) su Stable Diffusion 2 inpainting con LoRA: `prepara_df.py`, `addestra_df.py`, `genera_df.py`, `prepara_controlli_df.py` |
| `montaggio_dataset/` | composizione dei 9 dataset di addestramento: `prepara_bracci_v2.py`, `prepara_esplorativo.py`, `prepara_bracci_df.py`, `monta_bracci.py`, `monta_sf.py`; ritagli per i classificatori: `ritagli_sf.py`, `ritagli_13.py`, `prepara_dati_cnnp.py`, `prepara_dati_cnnp_13.py` |

### `2_conteggio/` – riconoscimento delle capsule
| Script | Modelli |
| --- | --- |
| `addestra_tf.py` | YOLO26n (pesi COCO, 640 px, 50 epoche): lo stesso modello trova le capsule (R-YOLO) e ne dà lo stato (C-YOLO) |
| `pezzi_conteggio.py` | R-CN, CenterNet-lite addestrata da zero (`comune/det_cnn.py`): trova e conta le capsule, senza stato |

### `3_stato/` – classificazione dello stato
| Script | Modelli |
| --- | --- |
| `pezzi_stato.py` | C-LR (110 caratteristiche + regressione logistica) e C-CNN0 (CNN da zero) sulle foto reali; prepara anche i ritagli 224 px di C-CNNp |
| `addestra_cls.py` | C-CNNp (YOLO26n-cls, pesi ImageNet, ritagli 224 px) |
| `addestra_sf_locale.py`, `addestra_13_locale.py` | C-LR e C-CNN0 sui dataset ampliati (modifiche 12 e 13) |

### `4_bolla_e_peso/` – misura della bolla e stima del peso
`valuta_peso.py`: bolla misurata con Hough, U-Net e YOLO-seg, retta peso = a + b × bolla tarata sul 28/7 e provata sul 3/8, varianti P-AREA, P-ESP, P-RIT3 e classi d'aria. I due segmentatori della bolla sono stati addestrati prima del test fisso e qui vengono solo usati.

### `5_risultati/` – valutazione e analisi
| Cartella | Script |
| --- | --- |
| `valutazione/` | `predici_test.py` (predizioni di tutti i modelli, lanciato una volta), `valuta_test.py` (conteggio, AUC per sessione, punto operativo, regola dei seed, McNemar), `confronti_preregistrati.py`, `valuta_robustezza.py` |
| `griglia_dataset/` | `unisci_sf.py`, `griglia_sf.py`, `griglia_13.py`: griglia 4 modelli × 9 dataset |
| `grafici_soglia/` | i grafici degli errori al variare della soglia: `figura_errori_soglia.png` (i 4 modelli allenati sulle foto reali) e `soglia_01` … `soglia_09` (un grafico per dataset, i 4 modelli a confronto) |
| `analisi_esplorative/` | analisi fatte dopo la valutazione, dichiarate come esplorative: errori al variare della soglia (`soglie.py`, `soglie_dataset.py`), dettagli della stima del peso (`peso_dettagli.py`), distribuzione dei dati sintetici (`distribuzioni.py`, `due_grafici.py`), riepiloghi del capitolo dei risultati (`analisi_cap5.py`) |

### `comune/` – moduli condivisi
`common.py`, `features.py` (caratteristiche di C-LR), `cls_cnn.py` (C-CNN0), `det_cnn.py` (R-CN), `det_common.py`, `seg_lib.py` (U-Net della bolla), `solo_yolo_copia.py` (copia identica del programma di riferimento del 27/10, che gli script di valutazione importano con questo nome).

> `pezzi_conteggio.py` e `pezzi_stato.py` nel test fisso erano un unico script (`pezzi_tf.py`): per la pubblicazione è stato diviso per fase, senza cambiare operazioni e impostazioni.

## Come si usa

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
export PYTHONPATH=$PWD/comune      # gli script importano i moduli di comune/
```

- Gli script si aspettano la struttura dei dati del progetto (`split.csv`, `master/capsule_master.csv`, cartelle delle foto), che non è inclusa.
- Gli addestramenti su GPU sono stati eseguiti su un cluster SLURM; i percorsi personali sono sostituiti da segnaposto (`<utente>`, `$USER`).
- FLUX.1 Kontext [dev], Stable Diffusion 2 inpainting e SAM 2.1 si scaricano dai rispettivi siti e sono soggetti alle loro licenze.

## Licenza

Il codice è distribuito con licenza MIT (vedi `LICENSE`). I modelli di terze parti usati (FLUX.1 Kontext [dev], Stable Diffusion 2, SAM 2.1, Ultralytics YOLO) restano soggetti alle rispettive licenze.
