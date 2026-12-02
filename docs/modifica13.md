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
