# Ispezione visiva di capsule di detersivo con YOLO – test fisso

Codice del **test fisso** della tesi magistrale di **Andrea Fasano** (tirocinio, novembre 2026): il confronto controllato, con regole scritte prima dei risultati, tra modelli per il conteggio, lo stato (buona, rotta, vuota) e la stima del peso di capsule di detersivo fotografate dall'alto, e tra dati di addestramento reali e sintetici (FLUX.1 Kontext, metodo classico, DefectFill).

> *English summary.* Code of the pre-registered "fixed test" of a master's thesis on visual inspection of liquid detergent pods: dataset split and synthetic data generation (FLUX.1 Kontext, classical copy-paste with SAM 2, a reimplementation of DefectFill), training of the compared models (YOLO26n, CenterNet-lite, handcrafted features + logistic regression, CNN from scratch, pretrained YOLO26n-cls), bubble-based weight estimation, and the evaluation scripts. Comments and documentation are in Italian.

**Dati, foto e pesi dei modelli non sono inclusi** (le foto sono del tirocinio). Gli esperimenti precedenti al test fisso (ottobre 2026) non sono in questo repository.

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

## Risultati principali

- **Conteggio:** YOLO conta esattamente 56–59 foto su 61 del test interno, con 0,06 capsule di errore medio per foto.
- **Stato** (AUC buone contro difettose, test interno / esterno): C-CNNp 0,970 / 0,919; C-YOLO 0,956 / 0,903; C-LR 0,914 / 0,858; C-CNN0 0,839 / 0,668.
- **Dati sintetici:** migliorano quasi sempre il test interno, ma sul test esterno aiutano solo C-CNN0. Il metodo classico è efficace quanto FLUX per i cambi di scena e migliore di DefectFill per i difetti.
- **Peso:** con la bolla misurata da YOLO-seg l'errore medio è 0,127 g (0,120 g con la bolla disegnata a mano, 0,166 g senza bolla).
