# HOI Pose Estimation

Progetto di Advanced Machine Learning (AML 2026-27): stima della posa di mano e oggetto da immagini RGB, a partire da [HaMeR](https://github.com/geopavlakos/hamer) e da un sottoinsieme di [DexYCB](https://dex-ycb.github.io/).

Gruppo: Nello, Alessio, Riccardo, Francesco. Task, scadenze e convenzioni sono in [ACTION_PLAN.md](ACTION_PLAN.md).

## Struttura

| Percorso | Contenuto |
|---|---|
| `data/` | Classi `Dataset` e preparazione dei dati |
| `dataset/` | Dati veri e propri (non su Git) |
| `models/` | Architetture |
| `utils/` | Geometria, metriche, loss, visualizzazione |
| `checkpoints/` | Pesi salvati (non su Git) |
| `notebooks/` | Notebook da eseguire su Colab |
| `train.py`, `eval.py` | Training e valutazione |

## Come lavorare

```bash
git clone git@github.com:DetoDT/HOI_AML_v2.git
cd HOI_AML_v2
pip install -r requirements.txt
```

Commit piccoli e frequenti. Non caricare mai dataset, pesi o file MANO.
