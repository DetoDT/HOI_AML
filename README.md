# HOI Pose Estimation

Advanced Machine Learning project (AY 2026-27): estimating the pose of a hand and the object it holds from RGB images, starting from [HaMeR](https://github.com/geopavlakos/hamer) and a subset of [DexYCB](https://dex-ycb.github.io/).

Group: Nello, Alessio, Riccardo, Francesco. Tasks, deadlines and technical choices are in [ACTION_PLAN.md](ACTION_PLAN.md) (in Italian).

## First-time setup

Each of us does this once:

1. **MANO.** Register at [mano.is.tue.mpg.de](https://mano.is.tue.mpg.de) and download "Models & Code" (`mano_v1_2.zip`). Put `MANO_RIGHT.pkl` and `MANO_LEFT.pkl` (from `mano_v1_2/models/`) in a folder named `mano` in your own Google Drive. The license is personal: do not share or commit these files.
2. **GitHub token.** Create a [classic token](https://github.com/settings/tokens) with the `repo` scope and save it in the Colab secrets as `GITHUB_TOKEN`. Fine-grained tokens do not work for collaborators of a personal repository.
3. **Weights & Biases.** Create an account at [wandb.ai](https://wandb.ai). All runs go to the project `hoi-aml`.
4. **Colab.** Open `notebooks/00_setup.ipynb` from *File > Open notebook > GitHub* (tick "Include private repos"), select a T4 GPU and run all the cells. The check in step 5 must report `OK` for every line that is not optional.

Once for the whole group: create the Google Drive folder `HOI_AML`, share it, and have everyone add a shortcut to it in "My Drive". It will hold crops, features and checkpoints.

## Structure

| Path | Content |
|---|---|
| `data/` | Data preparation and `Dataset` classes. `contract.py` defines the shared data format |
| `dataset/` | The actual data (not in Git) |
| `models/` | Architectures |
| `utils/` | Constants, calibration, setup scripts, geometry, metrics, losses, visualization |
| `checkpoints/` | Saved weights (not in Git) |
| `notebooks/` | Colab notebooks. `00_setup.ipynb` starts every session |
| `train.py`, `eval.py` | Training and evaluation |

## Branches

```
master        stable version, updated at the Wednesday sync points
└── dev       common branch for the intermediate steps
    ├── <your-name>   one personal branch each
    └── ...
```

Create your branch once, starting from `dev`:

```bash
git clone git@github.com:DetoDT/HOI_AML.git && cd HOI_AML
git switch dev
git switch -c your-name
git push -u origin your-name
```

Every day, on your branch:

```bash
git fetch origin && git merge origin/dev   # get the work of the others
# ... edit ...
git add <files> && git commit -m "Short message in English"
git push
```

- **Your branch → `dev`:** open a pull request as soon as a task is finished, because others may be waiting for it. GitHub proposes `master` as the base: **change it to `dev`**. Choose "Create a merge commit" (not "Squash"), otherwise the next merges of the same branch will conflict.
- **`dev` → `master`:** one pull request at each Wednesday sync point, after checking together that `dev` works.
- Never commit directly to `master` or `dev`.

## Working rules

- Files, commit messages and code comments are in English. The only exception is the action plan.
- Run scripts from the root of the repository, as modules: `python -m utils.check_setup`.
- Develop on `fake_batch()` until the real data is ready, and run `check_batch()` on real batches.
- Each file has one owner (see the action plan). `data/contract.py` and `utils/constants.py` belong to everyone: change them only after agreeing with the group.
- Make small commits.
- Never commit datasets, weights or MANO files. Clear the notebook outputs before committing if they are large.
