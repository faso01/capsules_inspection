# -*- coding: utf-8 -*-
"""Prompt di FLUX.1 Kontext per il test fisso, scritti il 5/11/2026 prima di qualsiasi generazione e di qualsiasi
risultato sul test. Le condizioni sono descritte a parole, senza guardare le foto di test.
- Cambio di sfondo: stessa struttura del prompt corretto del 28/10 (non nominare capsule ne' tavoli, chiedere di non
  aggiungere, togliere o spostare oggetti).
- Difetti (G4): dalle definizioni delle classi del 13/10 (rotta: film rotto o tagliato, afflosciato e pieghettato,
  liquido uscito in parte, il colore resta visibile; vuota: film trasparente senza liquido, si vede lo sfondo).
- Pozza (R2): si modifica solo la superficie attorno alla capsula; la capsula resta identica (la maschera la esclude).
"""
TIENI = ("Keep every transparent object exactly as it is, in the same position, scale and shape, with the same framing. "
         "Do not add, remove or move any object.")
LUCE = {"calda": "warm yellowish indoor light", "neutra": "neutral white daylight", "fredda": "cool bluish light"}

PROMPT = {
    # G1: gialle del 14/10 (bianco) portate sul telo verde
    "verde_neutra": "Change the plain white background to a dark green fabric background. " + TIENI,
    "verde_calda": "Change the plain white background to a dark green fabric background and light the scene with "
                   + LUCE["calda"] + ". " + TIENI,
    # G2b: verdi del telo verde portate sul bianco, con due luci (la luce neutra c'e' gia': G2a del 28/10)
    "bianco_calda": "Change the dark green background to a plain white background and light the scene with "
                    + LUCE["calda"] + ". " + TIENI,
    "bianco_fredda": "Change the dark green background to a plain white background and light the scene with "
                     + LUCE["fredda"] + ". " + TIENI,
    # G3: verdi sul telo verde, solo la luce cambia
    "luce_calda_verde": "Change the lighting of the scene to " + LUCE["calda"] + ". Keep the dark green background. " + TIENI,
    "luce_fredda_verde": "Change the lighting of the scene to " + LUCE["fredda"] + ". Keep the dark green background. " + TIENI,
    # R1: 15/10 (bianco), tre luci
    "luce_calda_bianco": "Change the lighting of the scene to " + LUCE["calda"] + ". Keep the white background. " + TIENI,
    "luce_neutra_bianco": "Change the lighting of the scene to " + LUCE["neutra"] + ". Keep the white background. " + TIENI,
    "luce_fredda_bianco": "Change the lighting of the scene to " + LUCE["fredda"] + ". Keep the white background. " + TIENI,
    # R3: 3/8 sul bianco, identico al prompt del 28/10 (come G2a)
    "bianco_28-10": ("Change the dark green background to a plain white background. Keep every transparent object exactly "
                     "as it is, in the same position, scale and shape, with the same framing. Do not add, remove or move any object."),
    # G4: difetti creati sulla capsula al centro del ritaglio
    "rotta": ("Make the liquid detergent pod in the center of the image torn and cut: its plastic film is ruptured, "
              "deflated and wrinkled, and part of the liquid has leaked out around it onto the surface. Keep the same "
              "liquid colour, the same size and position of the pod, the same camera angle, lighting and background. "
              "Do not change anything else."),
    "vuota": ("Make the liquid detergent pod in the center of the image completely empty: no liquid inside, only the "
              "crumpled transparent plastic film, through which the background is visible. Keep the same size and position "
              "of the pod, the same camera angle, lighting and background. Do not change anything else."),
    # R2: pozza attorno alla capsula al centro (la capsula non viene toccata)
    "togli_pozza": ("Remove the spilled liquid around the pod in the center of the image and show the clean, dry white "
                    "surface instead. Keep the pod itself exactly as it is. Do not change anything else."),
    "aggiungi_macchia": ("Add a small puddle of spilled transparent liquid on the white surface right next to the pod in "
                         "the center of the image, touching its edge. Keep the pod itself exactly as it is. Do not change "
                         "anything else."),
}

# Maschere delle modifiche locali, in multipli del semiasse del riquadro della capsula
MASCHERA = {
    "rotta": dict(tipo="capsula", k=1.35),          # anche un po' attorno: il liquido uscito
    "vuota": dict(tipo="capsula", k=1.15),
    "togli_pozza": dict(tipo="anello", k_in=1.02, k_out=2.8),   # la capsula resta identica
    "aggiungi_macchia": dict(tipo="anello", k_in=1.02, k_out=2.8),
}
# lato del ritaglio, in multipli del lato maggiore del riquadro: 2,2 per i difetti, 3,0 per la pozza (le pozze sono larghe)
LATO = {"rotta": 2.2, "vuota": 2.2, "togli_pozza": 3.0, "aggiungi_macchia": 3.0}
LATO_RITAGLIO = LATO
SFUMATURA = 0.035        # sigma della sfumatura della maschera, in frazione del lato del ritaglio

# ---------------------------------------------------------------------------------------------------------------------
# MODIFICA 4 (7/11/2026): nuovi prompt per G2b e G3. I prompt del 5/11 hanno fatto indovinare a FLUX il colore del
# liquido delle verdi (quasi trasparenti sul telo verde): ambra con la luce calda, azzurro con la fredda. Qui il colore
# del liquido e' scritto (verde menta chiaro, confermato da Andrea dal prodotto, non dalle foto di test), la luce e'
# moderata e descritta dal suo effetto sullo sfondo, solo frasi positive. Testo mostrato ad Andrea in italiano e
# approvato il 7/11; a FLUX va in inglese (il codificatore del testo e' addestrato sull'inglese).
TIENI_V2 = ("The pods are transparent and contain a pale mint-green liquid, which stays pale mint green in every pod. "
            "Only brightness, shadows and reflections change. Keep every object in the same position, scale and shape, "
            "with the same framing. Do not add, remove or move any object.")
PROMPT.update({
    "bianco_calda_v2": "Replace the dark green cloth with a smooth sheet of plain white paper. Light the scene with a warm "
                       "lamp, only slightly warmer than daylight: the white paper takes a faint cream tint. " + TIENI_V2,
    "bianco_fredda_v2": "Replace the dark green cloth with a smooth sheet of plain white paper. Light the scene with a cool "
                        "lamp, only slightly cooler than daylight: the white paper takes a faint bluish tint. " + TIENI_V2,
    "luce_calda_verde_v2": "Make the lighting of the scene slightly warmer, like an incandescent lamp: the dark green cloth "
                           "stays dark green, just a little warmer. " + TIENI_V2,
    "luce_fredda_verde_v2": "Make the lighting of the scene slightly cooler, like overcast daylight: the dark green cloth "
                            "stays dark green, just a little cooler. " + TIENI_V2,
})

# MODIFICA 5 (9/11/2026): le 3 foto dell'11/9 con capsule VUOTE (101919, 102247, 102508) non possono avere il prompt
# *_v2, che dice "contengono un liquido verde menta": riempirebbe capsule etichettate vuote. Per loro un prompt a parte
# (job 10); le loro immagini dei job 8 e 9 si scartano. Queste 12 immagini non hanno pilota: si guardano tutte, una per una.
TIENI_V2_VUOTA = ("The pods are empty: only crumpled, clear transparent plastic film with no liquid inside, with at most "
                  "faint pale-green traces in the folds. Only brightness, shadows and reflections change. Keep every object "
                  "in the same position, scale and shape, with the same framing. Do not add, remove or move any object.")
PROMPT.update({k + "_vuota": PROMPT[k].replace(TIENI_V2, TIENI_V2_VUOTA)
               for k in ("bianco_calda_v2", "bianco_fredda_v2", "luce_calda_verde_v2", "luce_fredda_verde_v2")})
