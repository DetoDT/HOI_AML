# Action Plan: HOI Pose Estimation (AML 2026-27)

Gruppo: Nello, Alessio, Riccardo, Francesco. Periodo: **mer 30 dicembre 2026 – sab 30 gennaio 2027**.
Lavoro finito entro mer 27 gennaio; 28–30 gennaio sono margine.

## 1. In sintesi

- **Cosa consegniamo:** codice PyTorch con notebook/script per riprodurre i risultati, e il report con le discussioni richieste.
- **Cosa facciamo:** le 3 parti obbligatorie più **una sola** estensione, **Contact Pose Estimation (ContactNet)**.
- **Obiettivo minimo:** battere la riga Baseline della Tabella 2 su tutte e 10 le metriche.
- **Come ci dividiamo:** 4 filoni paralleli da 13 giornate-persona ciascuno (circa 3 giorni a settimana). Ogni file ha un solo proprietario.
- **Come evitiamo di aspettarci:** formato dei dati e convenzioni sono fissati dal primo giorno (sezione 4). Ognuno lavora su dati finti finché non arrivano quelli veri.

| | Filone | Parte del progetto |
|---|---|---|
| **Alessio** | Dati e ContactNet | Parte 1 (dataset, split, augmentation), estensione |
| **Riccardo** | Geometria e visualizzazione | Parte 1 (oggetto attivo, ispezione), ADD/PD, risultati qualitativi |
| **Nello** | HaMeR | Parte 2 completa, feature per la Parte 3, riproducibilità |
| **Francesco** | Modello HOI e valutazione | Metriche mano, Parte 3, analisi errori |

I nomi seguono le domande già fatte su Discord (Alessio sullo split, Nello sul calcolo). I filoni hanno lo stesso peso, quindi potete scambiarveli, ma solo entro il 31 dicembre.

**Perché ContactNet e non le altre estensioni.** Le etichette di contatto servono già nella Parte 1 per trovare l'oggetto attivo, e si allena solo un piccolo MLP su feature congelate. Multi-view richiede una nuova architettura di fusione; Knowledge Distillation richiede di allenare un altro backbone. Entrambe pesano molto di più su Colab.

## 2. Scelte tecniche

### Già decise

| Tema | Scelta | Fonte |
|---|---|---|
| Split | Per scena: 80 train / 10 val / 10 test. **Train = prove 1–4 di ogni oggetto; val e test = le 20 quinte prove** | Q&A + codice DexYCB: lo split ufficiale `s0`, usato per HaMeR, esclude proprio le quinte prove |
| Bilanciamento val/test | Coppie di oggetti simili, uno in val e uno in test (sotto), tenendo pari anche mani destre e sinistre | Q&A (risposta ad Alessio) |
| Oggetto attivo | Distanza mesh–mesh mano–oggetto ≤ 5 mm | PDF + Q&A (2–5 mm) |
| Frame scartati | `joint_3d == -1`; nessun giunto 2D dentro 640×480 | Q&A (risposta a Michele) |
| Crop | Centrati sulla mano, ricavati dalla ground truth. Niente detector | Presentazione della TA: "Use the GT to generate the data that you need […] (e.g. the crops, key points, etc)" |
| Augmentation (solo train) | ColorJitter e GaussianBlur, più RandomGrayscale, RandomErasing e piccolo jitter del crop | PDF + Q&A + Lab 1 |
| Niente flip o rotazioni casuali | Cambierebbero le etichette 3D e il lato della mano | – |
| Modello HOI | Encoder ViT di HaMeR congelato → average pooling → proiezione condivisa → 3 teste MLP | PDF, testo della Parte 3 |
| Loss | MSE multi-task | PDF |
| Struttura repo, W&B, Colab | Struttura di `lab-project-skeleton`, in una repo privata (un fork sarebbe pubblico) | Lab 3 + Q&A |

Coppie proposte per val/test: master_chef_can–tomato_soup_can, cracker_box–sugar_box, mustard_bottle–bleach_cleanser, tuna_fish_can–potted_meat_can, pudding_box–gelatin_box, bowl–mug, wood_block–foam_brick, banana–large_marker, scissors–extra_large_clamp, pitcher_base–power_drill.

### In attesa della TA: partiamo comunque con questi default

| Domanda aperta | Default |
|---|---|
| Frame senza contatto | Esclusi da tutti gli split, così le Tabelle 1 e 2 usano gli stessi frame |
| "Training HaMeR": fine-tuning o da zero? | Fine-tuning dal checkpoint pre-addestrato |
| PD: massimo o media? | Profondità massima per frame, mediata sui frame |
| RRV: quale radice? | Polso (giunto 0), come per RRJ |
| Giunti in Tabella 2: testa giunti o mesh MANO? | Testa giunti + traslazione predetta |
| Dare al modello posizione e scala del crop? | Sì |

### Le metriche

Errori in mm. Nella valutazione ufficiale DexYCB, root = polso e Procrustes include la scala.

| Metrica | Definizione |
|---|---|
| MPJPE / MPVPE | Errore medio nel sistema camera, senza allineamento (21 giunti / 778 vertici) |
| RRJ / RRV | Come sopra, dopo aver sottratto il polso |
| PAJ / PAV | Come sopra, dopo allineamento Procrustes |
| AUCJ / AUCV | Area sotto la curva PCK 0–50 mm, sugli errori **assoluti** |
| ADD | Distanza media tra i vertici dell'oggetto in posa predetta e in posa vera |
| PD | Quanto i vertici della mano entrano nell'oggetto |

Due cose ricavate dai numeri della Baseline:

- **Le AUC sono sugli errori assoluti.** L'AUC vale almeno 1 − errore medio / 50. Con RRJ = 21,20 sarebbe almeno 0,58 e con PAJ = 11,02 almeno 0,78, mentre la tabella dà 0,11. La domanda alla TA su questo punto si può togliere.
- **Giunti e vertici della Baseline sembrano venire da due teste diverse.** RRJ = 21,20 e RRV = 64,51 difficilmente escono dalla stessa mesh. È un'ipotesi: va confermata dalla TA.

Per PAV il PDF riporta sia 8,80 (Tabelle 2 e 4) sia 9,93 (pagina 6). Puntiamo a **8,80**, il più severo.

## 3. Struttura del repository

| File | Contenuto | Proprietario |
|---|---|---|
| `data/contract.py` | Formato dei dati, `fake_batch()`, `check_batch()` | Comune (pronto) |
| `utils/constants.py`, `utils/calibration.py` | Percorsi, oggetti, giunti, intrinseche delle camere | Comune (pronto) |
| `utils/download.py`, `utils/prepare_mano.py`, `utils/check_setup.py` | Script di setup | Comune (pronto) |
| `notebooks/00_setup.ipynb` | Inizio di ogni sessione Colab | Comune (pronto) |
| `data/prepare.py` | Indice CSV, filtri, split, crop salvati su disco | Alessio |
| `data/dexycb.py` | Classe `Dataset`, augmentation | Alessio |
| `models/contactnet.py` | Testa di contatto | Alessio |
| `utils/mano.py` | Mesh e giunti di ground truth | Riccardo |
| `utils/geometry.py` | Distanze, specchiatura, ADD, PD | Riccardo |
| `utils/viz.py` | Proiezioni e rendering | Riccardo |
| `models/hamer_wrapper.py` | Caricamento HaMeR, camera, feature | Nello |
| `train_hamer.py` | Fine-tuning HaMeR | Nello |
| `utils/metrics.py` | 8 metriche della mano | Francesco |
| `models/hoi_model.py`, `utils/losses.py` | Modello HOI e loss | Francesco |
| `train.py`, `eval.py` | `--model hoi` o `--model contact` | Francesco (Alessio aggiunge contact) |
| `notebooks/01…04` | Ispezione, HaMeR, HOI, contatto | Riccardo, Nello, Francesco, Alessio |

I file comuni si cambiano solo d'accordo con il gruppo. `dataset/` e `checkpoints/` restano fuori da Git (Lab 3: mai caricare dataset su GitHub). Codice, commenti, commit e gli altri file sono in inglese; solo questo piano è in italiano.

**Branch:** `master` (versione stabile) → `dev` (branch comune per gli step intermedi) → un branch personale a testa, creato da `dev`. Chi finisce un task apre subito una pull request verso `dev`, così chi lo aspetta può partire. `dev` passa in `master` ai punti di sincronizzazione del mercoledì. I comandi sono nel README.

## 4. Convenzioni comuni

Tutto in **metri**, nel **sistema della camera**, sempre in **mano destra canonica**. Le metriche convertono in mm. Il riferimento è `data/contract.py`.

Ogni elemento del `Dataset` è un dizionario:

| Chiave | Forma | Significato |
|---|---|---|
| `image` | 3×256×256 | Crop normalizzato ImageNet |
| `K` | 3×3 | Intrinseche dell'immagine originale |
| `bbox_info` | 3 | `(cx−ppx)/fx, (cy−ppy)/fy, lato/fx` |
| `is_right` | – | Falso se il crop è stato specchiato |
| `obj_id` | – | Indice dell'oggetto attivo, 0–19 |
| `hand_rot` | 16×3×3 | Rotazioni MANO |
| `hand_trans` | 3 | Posizione del polso |
| `verts`, `joints` | 778×3, 21×3 | Ground truth, ordine giunti DexYCB |
| `obj_rot`, `obj_trans` | 4, 3 | Quaternione `(w,x,y,z)` e traslazione |
| `contact` | 778 | 1 se il vertice è entro 5 mm |
| `frame_id` | testo | `scena/camera/frame` |

Le predizioni usano gli stessi nomi: `verts`, `joints`, `hand_rot`, `hand_trans`, `obj_rot`, `obj_trans`, `contact_logits`. `fake_batch()` restituisce dati casuali in questo formato; `check_batch()` trova unità sbagliate, specchiature sbagliate e frame da scartare.

### Trappole da evitare

| Trappola | Cosa fare | Chi |
|---|---|---|
| **Mani sinistre.** Le prove 3–4 sono con la sinistra, ma HaMeR gestisce solo la destra | Specchiare immagine, mano **e oggetto**: con `S = diag(−1,1,1)`, `t' = S·t` e `R' = S·R·S`. Tornare indietro prima delle metriche. Test: andata e ritorno deve dare errore zero | Riccardo |
| **Formato MANO.** DexYCB salva la posa in PCA con posa media; HaMeR usa rotazioni assolute | Convertire e verificare che i giunti ottenuti coincidano con `joint_3d` (< 1 mm) | Riccardo |
| **Shape β.** Il soggetto 01 ha una sola calibrazione (mano destra), che DexYCB usa per entrambe le mani | Calcolare la mesh vera con il modello MANO del lato giusto, poi specchiarla. Supervisionare i vertici, non β. Verificare che i vertici dei due modelli si corrispondano | Riccardo |
| **Pose in `pose.npz`.** I quaternioni sono `(x,y,z,w)`, nel sistema della camera master. I file `labels_*.npz` usano matrici, nel sistema della propria camera | Usare `labels_*.npz` per i campioni e `pose.npz` per i contatti | Riccardo, Alessio |
| **Mesh degli oggetti.** Sembrano aperte per via dei vertici duplicati | Chiamare `merge_vertices(merge_tex=True, merge_norm=True)`: 19 su 20 diventano chiuse | Riccardo |
| **Punte delle dita.** DexYCB usa i vertici 745, 317, 444, 556, 673; HaMeR usa 744, 320, 443, 554, 671 | Ricalcolare le punte di HaMeR con `TIP_VERTICES`, altrimenti si misura un errore inesistente | Nello |
| **Camera di HaMeR.** Assume focale fittizia e centro immagine | Convertire nella camera reale con `K`: `tz = 2·f / (lato·s)` | Nello |
| **Quaternioni.** `q` e `−q` sono la stessa rotazione | Allineare il segno prima della MSE | Francesco |
| **Profondità da un crop.** Dal solo ritaglio non si capisce dove sia la mano nell'immagine | Concatenare `bbox_info` alle feature | Francesco |

### Come risparmiare tempo di calcolo

- **Contatti una volta per istante, non per immagine.** La geometria mano–oggetto è la stessa nelle 8 camere (verificato su una scena: differenze sotto 0,003 mm) e `pose.npz` ha già le pose di tutta la scena. Si passa da circa 58.000 a circa 7.300 calcoli. Salvare le distanze, non solo 0/1, così la soglia si può cambiare gratis.
- **Feature precalcolate.** L'encoder è congelato, quindi Nello estrae una volta il vettore da 1280 valori per ogni immagine (4 versioni augmentate per il train, 1 per val e test). Francesco e Alessio allenano le teste in pochi minuti senza occupare GPU.
- **Drive gratuito ha 15 GB.** Dataset (12), HaMeR (6) e modelli YCB (1,4) non ci stanno. Scaricarli in Colab ogni volta e salvare su Drive solo crop, etichette, feature e pesi allenati.

## 5. Task

"gp" = giornate-persona. Le dipendenze indicano cosa serve per **finire**: si può iniziare prima con dati finti o poche scene.

### Tutti

| ID | Task | gp | Quando |
|---|---|---|---|
| S0 | Setup comune. **Codice: fatto il 30 dic.** Passaggi personali nel README: registrazione MANO, token GitHub, account W&B, esecuzione di `00_setup.ipynb` | 0,5 | 30–31 dic |
| L | Un punto di letteratura a testa: Alessio *task HOI*, Riccardo *rappresentazioni*, Francesco *metriche*, Nello *loss* | 1 | entro 13 gen |
| W | Scrittura della propria parte di report | 1,5 | 21–25 gen |
| Z | Revisione incrociata e prova di riproducibilità | 0,5 | 26–27 gen |

### Alessio: dati e ContactNet

| ID | Task | gp | Quando | Dipende da |
|---|---|---|---|---|
| A1 | Indice CSV di tutti i frame (scena, camera, lato mano, oggetto) e filtri di validità | 2 | 2–4 gen | S0 |
| A2 | Split per scena con bilanciamento; lista salvata nel repo | 0,5 | 4 gen | A1 |
| A3 | Crop salvati su disco, specchiatura, `bbox_info` | 2 | 4–6 gen | A1, R1 |
| A4 | `Dataset`, `DataLoader`, augmentation | 1 | 7 gen | A3, R2 |
| A5 | ContactNet: MLP → 778 logit, `BCEWithLogitsLoss`, backbone e teste di posa congelati | 2,5 | 9–17 gen | N6, R2, F4 (v1) |
| A6 | Tabella 3 (Precision, Recall, F1, IoU), figura dei contatti, schema dell'architettura | 1,5 | 18–20 gen | A5 |

### Riccardo: geometria e visualizzazione

| ID | Task | gp | Quando | Dipende da |
|---|---|---|---|---|
| R1 | Mesh e giunti di ground truth da `pose_m`; verifica con `joint_3d`; specchiatura | 1,5 | 2–3 gen | S0 |
| R2 | Distanza punto–superficie, oggetto attivo, etichette di contatto | 2 | 4–6 gen | R1 |
| R3 | Notebook di ispezione: RGB, depth, giunti, assi degli oggetti (Figura 2), statistiche dei filtri | 1,5 | 7–8 gen | A1, R2 |
| R4 | ADD e PD | 1 | 9 gen | R1 |
| R5 | Rendering di mesh mano e oggetto con α = 0,65, ground truth accanto alla predizione (Figura 4) | 2 | 10–13 gen | R1 |
| R6 | Galleria qualitativa con diagnosi: disallineamento, occlusioni, profondità, compenetrazione | 1,5 | 18–20 gen | R5, F4 |

### Nello: HaMeR

| ID | Task | gp | Quando | Dipende da |
|---|---|---|---|---|
| N1 | HaMeR in Colab senza detector (ViTPose e detectron2 servono solo alla demo); velocità e memoria su T4 | 2 | 2–4 gen | S0 |
| N2 | Inferenza pre-addestrata, camera reale, punte delle dita | 1,5 | 4–6 gen | N1 |
| N3 | Training di HaMeR su DexYCB: loss 3D e 2D del paper, senza quella avversaria (serve per immagini con soli keypoint 2D) | 2 | 7–9 gen | A4 |
| N6 | Estrazione feature dell'encoder congelato per tutti gli split | 1 | 8 gen | A4, N1 |
| N4 | Run di training, scelta del modello su validation | 1,5 | 10–13 gen | N3 |
| N5 | Tabella 1 e discussione pre-addestrato vs allenato | 0,5 | 14–15 gen | N4, F1 |
| N7 | Notebook unico che riproduce tutte le tabelle, README e `requirements.txt` finali | 1 | 18–20 gen | F5 |

### Francesco: modello HOI e valutazione

| ID | Task | gp | Quando | Dipende da |
|---|---|---|---|---|
| F1 | 8 metriche della mano, con test su casi noti | 1,5 | 2–3 gen | S0 |
| F2 | `HOIModel`, provato su `fake_batch()` | 1,5 | 4–5 gen | S0 |
| F3 | Loss, `train.py`, log W&B; prova di overfitting su un solo batch | 1,5 | 5–7 gen | F2 |
| F4 | Training v1 (entro 13 gen), poi ricerca di learning rate, batch size e pesi della loss su validation | 2,5 | 9–17 gen | N6, F3 |
| F5 | `eval.py` e Tabella 2 | 1 | 18 gen | F4, R4, N2 |
| F6 | Analisi errori: mano o oggetto, traslazione o rotazione, per oggetto | 1 | 19–20 gen | F5 |
| F7 | Schema dell'architettura HOI | 0,5 | 20 gen | F4 |

### Carico

| | Task propri | Comuni | Totale |
|---|---|---|---|
| Alessio | 9,5 | 3,5 | **13** |
| Riccardo | 9,5 | 3,5 | **13** |
| Nello | 9,5 | 3,5 | **13** |
| Francesco | 9,5 | 3,5 | **13** |

## 6. Il modello, in concreto

**HOI (Parte 3)**

```
crop 256×256 → ViT-H di HaMeR (congelato) → average pooling → 1280
[1280 + bbox_info] → proiezione condivisa → z (512)

testa 1 (MLP)  z                    → rotazioni MANO (16×6), β (10), traslazione mano (3)
testa 2 (MLP)  z                    → 21 giunti relativi al polso (21×3)
testa 3 (MLP)  z + embedding oggetto → traslazione oggetto (3), quaternione normalizzato (4)
```

```
L = λ1·L_mesh + λ2·L_giunti + λ3·L_trasl_mano + λ4·L_trasl_ogg + λ5·L_rot_ogg + λ6·L_relativa

L_mesh     = MSE sulle rotazioni MANO + MSE sui vertici relativi al polso
L_relativa = MSE su (traslazione oggetto − traslazione mano)
```

**ContactNet (estensione)**: `z congelato → MLP → 778 logit`. Parametri da descrivere nel report: soglia 5 mm, tipo di distanza, dimensioni dell'MLP, soglia di probabilità scelta su validation. Partiamo con BCE semplice; se il recall è vicino a zero, aggiungiamo `pos_weight` (lo sbilanciamento è il tema del paper [8]).

**HaMeR (Parte 2)**: l'intero modello ha 671 milioni di parametri. Pesi, gradienti e stati di AdamW occupano circa 10,7 GB sui circa 15 disponibili su T4. Nello prova quindi il training completo con mixed precision, gradient checkpointing e batch piccolo; **se non ci sta o è troppo lento, congela il backbone e allena solo il decoder** (transfer learning, Lab 5), dichiarandolo nel report.

## 7. Punti di sincronizzazione

Ogni mercoledì, dopo l'incontro con la TA (17:00–18:00). Se `dev` funziona, lo si unisce a `master`.

| Data | Deve essere pronto | Decisione da prendere |
|---|---|---|
| **Mer 6 gen** | Indice e split; mesh vere verificate; contatti; HaMeR gira; metriche e modello funzionano su dati finti | Training completo di HaMeR o solo decoder |
| **Mer 13 gen** | HOI v1 allenato; HaMeR allenato; rendering pronto; letteratura | Attivare il piano B del modello HOI? |
| **Mer 20 gen** | Tabelle 1, 2 e 3 e figure definitive. **Modelli congelati: niente nuovi esperimenti** | – |
| **Mer 27 gen** | Report completo; repo rieseguito da zero da chi non l'ha scritto | Consegna |

**Percorso critico:** A1 → A3 → A4 → N6 → F4 → F5. Un ritardo qui ritarda tutti. Se il 6 gennaio i crop non sono pronti, Riccardo aiuta Alessio e rimanda R3.

## 8. Rischi e piano B

| Rischio | Segnale | Cosa facciamo |
|---|---|---|
| HOI non batte la Baseline | v1 del 13 gennaio | 1) Ritoccare i pesi λ. 2) Sostituire l'average pooling con il decoder pre-addestrato di HaMeR, cioè il "Transformer Head" della Figura 3. Francesco e Nello, entro il 17 gennaio |
| Quote GPU di Colab | Sessioni interrotte | Checkpoint su Drive a ogni epoca. Solo Nello ha un training pesante: gli altri allenano su feature precalcolate e possono farsi carico di una parte dei run di HaMeR |
| La TA non risponde durante le feste | Nessuna risposta entro il 6 gennaio | Si va avanti con i default della sezione 2, dichiarati nel report |
| PD inaffidabile su `large_marker`, l'unica mesh che resta aperta | PD della ground truth non vicina a zero | Usare il segno delle normali per quell'oggetto |
| Troppo tempo per epoca su HaMeR | Misura di N1 | Usare un frame ogni due, solo nel train |

## 9. Domande per la TA

Delle nostre 11 domande iniziali ne restano 6 (messaggio pronto da incollare). Alle altre rispondono già PDF, Q&A, presentazione o codice di DexYCB e HaMeR.

> Hi Stephany, a few quick questions about the HOI project:
>
> 1. Frames without hand-object contact: can we exclude them from train, val and test?
> 2. Table 1, "HaMeR": is fine-tuning from the pretrained checkpoint okay, or should it be trained from scratch? If full training does not fit on Colab, can we freeze the ViT backbone?
> 3. Table 2: are the joint metrics computed from the joint head or from the MANO mesh? Is RRV relative to the wrist?
> 4. Is PD the maximum or the mean penetration depth per frame?
> 5. Can we also give the model the crop position and scale (from the camera intrinsics), to recover global translation?
> 6. What are the submission deadline, the report template and the page limit?

## 10. Report

| Sezione | Autore |
|---|---|
| Letteratura (4 punti del PDF) | Uno a testa |
| Dataset, split, augmentation | Alessio |
| Ispezione, oggetto attivo, risultati qualitativi | Riccardo |
| HaMeR, Tabella 1 e discussione | Nello |
| Modello HOI, Tabella 2, analisi errori | Francesco |
| ContactNet, Tabella 3, schema | Alessio |
| Introduzione e conclusioni | Nello e Riccardo |

Limite da dichiarare: usiamo un solo soggetto e 8 camere fisse, quindi i risultati non dicono nulla su persone o ambienti nuovi. HaMeR pre-addestrato ha già visto le nostre scene di train, ma non quelle di test.

## 11. Controllo finale: richieste del PDF

| Richiesta | Task |
|---|---|
| Letteratura: tassonomia, rappresentazioni, metriche, loss | L |
| Split 80/10/10 | A2 |
| Classe dataset e caricamento efficiente | A3, A4 |
| Ispezione dei batch (Figura 2) | R3 |
| Oggetto attivo e frame senza contatto | R2 |
| Data augmentation | A4 |
| HaMeR pre-addestrato e allenato, Tabella 1, discussione | N2–N5 |
| Modello HOI: encoder congelato, pooling, 3 teste | F2 |
| Loss multi-task | F3 |
| 10 metriche, Tabella 2 | F1, R4, F5 |
| Analisi delle fonti di errore | F6 |
| Risultati qualitativi (Figura 4) | R5, R6 |
| Una estensione: contact map, Tabella 3, schema, parametri | R2, A5, A6 |
| Codice riproducibile e report | N7, W, Z |

**Fuori dal piano, di proposito:** altre estensioni, detector di mani, uso della depth come input, modelli temporali, interfacce o demo.
