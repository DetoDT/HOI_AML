# Action Plan: HOI Pose Estimation (AML 2026-27)

Group: Nello, Alessio, Riccardo, Francesco. Period: **Wed 30 December 2026 – Sat 30 January 2027**.
Work is finished by Wed 27 January; 28–30 January is buffer.

## 1. Summary

- **What we deliver:** PyTorch code with the notebooks and scripts to reproduce the results, and the report with the required discussions.
- **What we do:** the 3 mandatory parts plus **one** extension, **Contact Pose Estimation (ContactNet)**.
- **Minimum goal:** beat the Baseline row of Table 2 on all 10 metrics.
- **How we split the work:** 4 parallel tracks of 13 person-days each (about 3 days a week). Every file has one owner.
- **How we avoid waiting for each other:** the data format and the conventions are fixed from day one (section 4). Everyone works on fake data until the real data arrives.

| | Track | Part of the project |
|---|---|---|
| **Alessio** | Data and ContactNet | Part 1 (dataset, split, augmentation), extension |
| **Riccardo** | Geometry and visualization | Part 1 (active object, inspection), ADD/PD, qualitative results |
| **Nello** | HaMeR | All of Part 2, features for Part 3, reproducibility |
| **Francesco** | HOI model and evaluation | Hand metrics, Part 3, error analysis |

The names follow the questions already asked on Discord (Alessio about the split, Nello about compute). The tracks have the same weight, so you can swap them, but only until 31 December.

**Why ContactNet and not the other extensions.** Part 1 already needs the contact labels to find the active object, and only a small MLP is trained on frozen features. Multi-view needs a new fusion architecture; Knowledge Distillation needs training another backbone. Both are much heavier on Colab.

## 2. Technical choices

### Already decided

| Topic | Choice | Source |
|---|---|---|
| Split | By scene: 80 train / 10 val / 10 test. **Train = trials 1–4 of each object; val and test = the 20 fifth trials** | Q&A + DexYCB code: the official `s0` split, used to train HaMeR, leaves out exactly the fifth trials |
| Val/test balance | Pairs of similar objects, one in val and one in test (below), keeping left and right hands even | Q&A (answer to Alessio) |
| Active object | Mesh-to-mesh hand-object distance ≤ 5 mm | PDF + Q&A (2–5 mm) |
| Discarded frames | `joint_3d == -1`; no 2D joint inside 640×480 | Q&A (answer to Michele) |
| Crops | Centered on the hand, from the ground truth. No detector | TA presentation: "Use the GT to generate the data that you need […] (e.g. the crops, key points, etc)" |
| Augmentation (train only) | ColorJitter and GaussianBlur, plus RandomGrayscale, RandomErasing and a small crop jitter | PDF + Q&A + Lab 1 |
| No random flips or rotations | They would change the 3D labels and the hand side | – |
| HOI model | Frozen HaMeR ViT encoder → average pooling → shared projection → 3 MLP heads | PDF, text of Part 3 |
| Loss | Multi-task MSE | PDF |
| Repo structure, W&B, Colab | Structure of `lab-project-skeleton`, in a private repo (a fork would be public) | Lab 3 + Q&A |

Proposed val/test pairs: master_chef_can–tomato_soup_can, cracker_box–sugar_box, mustard_bottle–bleach_cleanser, tuna_fish_can–potted_meat_can, pudding_box–gelatin_box, bowl–mug, wood_block–foam_brick, banana–large_marker, scissors–extra_large_clamp, pitcher_base–power_drill.

### Waiting for the TA: we start with these defaults

| Open question | Default |
|---|---|
| Frames without contact | Excluded from all splits, so that Tables 1 and 2 use the same frames |
| "Training HaMeR": fine-tuning or from scratch? | Fine-tuning from the pretrained checkpoint |
| PD: maximum or mean? | Maximum depth per frame, averaged over the frames |
| RRV: which root? | Wrist (joint 0), as for RRJ |
| Joints in Table 2: joint head or MANO mesh? | Joint head + predicted translation |
| Can the model receive the crop position and scale? | Yes |

### Metrics

Errors in mm. As in the official DexYCB evaluation, the root is the wrist and Procrustes includes the scale.

| Metric | Definition |
|---|---|
| MPJPE / MPVPE | Mean error in the camera frame, no alignment (21 joints / 778 vertices) |
| RRJ / RRV | Same, after subtracting the wrist |
| PAJ / PAV | Same, after Procrustes alignment |
| AUCJ / AUCV | Area under the PCK curve, 0–50 mm, on the **absolute** errors |
| ADD | Mean distance between the object vertices in the predicted and in the true pose |
| PD | How deep the hand vertices go into the object |

Two facts we can derive from the Baseline numbers:

- **The AUCs use the absolute errors.** The AUC is at least 1 − mean error / 50. With RRJ = 21.20 it would be at least 0.58, and with PAJ = 11.02 at least 0.78, but the table says 0.11. We no longer need to ask the TA about this.
- **The joints and vertices of the Baseline seem to come from two different heads.** RRJ = 21.20 and RRV = 64.51 can hardly come from the same mesh. This is a hypothesis: the TA must confirm it.

For PAV the PDF reports both 8.80 (Tables 2 and 4) and 9.93 (page 6). We aim for **8.80**, the stricter one.

## 3. Repository structure

| File | Content | Owner |
|---|---|---|
| `data/contract.py` | Data format, `fake_batch()`, `check_batch()` | Shared (ready) |
| `utils/constants.py`, `utils/calibration.py` | Paths, objects, joints, camera intrinsics | Shared (ready) |
| `utils/download.py`, `utils/prepare_mano.py`, `utils/check_setup.py` | Setup scripts | Shared (ready) |
| `notebooks/00_setup.ipynb` | Start of every Colab session | Shared (ready) |
| `data/prepare.py` | CSV index, filters, split, crops saved to disk | Alessio |
| `data/dexycb.py` | `Dataset` class, augmentation | Alessio |
| `models/contactnet.py` | Contact head | Alessio |
| `utils/mano.py` | Ground-truth meshes and joints | Riccardo |
| `utils/geometry.py` | Distances, mirroring, ADD, PD | Riccardo |
| `utils/viz.py` | Projections and rendering | Riccardo |
| `models/hamer_wrapper.py` | HaMeR loading, camera, features | Nello |
| `train_hamer.py` | HaMeR fine-tuning | Nello |
| `utils/metrics.py` | The 8 hand metrics | Francesco |
| `models/hoi_model.py`, `utils/losses.py` | HOI model and loss | Francesco |
| `train.py`, `eval.py` | `--model hoi` or `--model contact` | Francesco (Alessio adds contact) |
| `notebooks/01…04` | Inspection, HaMeR, HOI, contact | Riccardo, Nello, Francesco, Alessio |

Shared files change only after agreeing with the group. `dataset/` and `checkpoints/` stay out of Git (Lab 3: never push datasets to GitHub).

## 4. Shared conventions

Everything is in **meters**, in the **camera frame**, always in **canonical right-hand space**. The metrics convert to mm. The reference is `data/contract.py`.

Each element of the `Dataset` is a dictionary:

| Key | Shape | Meaning |
|---|---|---|
| `image` | 3×256×256 | ImageNet-normalized crop |
| `K` | 3×3 | Intrinsics of the original image |
| `bbox_info` | 3 | `(cx−ppx)/fx, (cy−ppy)/fy, side/fx` |
| `is_right` | – | False if the crop was mirrored |
| `obj_id` | – | Index of the active object, 0–19 |
| `hand_rot` | 16×3×3 | MANO rotations |
| `hand_trans` | 3 | Wrist position |
| `verts`, `joints` | 778×3, 21×3 | Ground truth, DexYCB joint order |
| `obj_rot`, `obj_trans` | 4, 3 | Quaternion `(w,x,y,z)` and translation |
| `contact` | 778 | 1 if the vertex is within 5 mm |
| `frame_id` | text | `scene/serial/frame` |

Predictions use the same names: `verts`, `joints`, `hand_rot`, `hand_trans`, `obj_rot`, `obj_trans`, `contact_logits`. `fake_batch()` returns random data in this format; `check_batch()` finds wrong units, wrong mirroring and frames to discard.

### Pitfalls

| Pitfall | What to do | Who |
|---|---|---|
| **Left hands.** Trials 3–4 use the left hand, but HaMeR only handles the right one | Mirror the image, the hand **and the object**: with `S = diag(−1,1,1)`, `t' = S·t` and `R' = S·R·S`. Mirror back before the metrics. Test: a round trip must give zero error | Riccardo |
| **MANO format.** DexYCB stores the pose as PCA with a mean pose; HaMeR uses absolute rotations | Convert, and check that the resulting joints match `joint_3d` (< 1 mm) | Riccardo |
| **Shape β.** Subject 01 has a single calibration (right hand), used by DexYCB for both hands | Compute the true mesh with the MANO model of the correct side, then mirror it. Supervise the vertices, not β. Check that the vertices of the two models correspond | Riccardo |
| **Poses in `pose.npz`.** Quaternions are `(x,y,z,w)`, in the frame of the master camera. The `labels_*.npz` files use matrices, in the frame of their own camera | Use `labels_*.npz` for the samples and `pose.npz` for the contacts | Riccardo, Alessio |
| **Object meshes.** They look open because of duplicated vertices | Call `merge_vertices(merge_tex=True, merge_norm=True)`: 19 out of 20 become watertight | Riccardo |
| **Fingertips.** DexYCB uses vertices 745, 317, 444, 556, 673; HaMeR uses 744, 320, 443, 554, 671 | Recompute the HaMeR fingertips with `TIP_VERTICES`, otherwise we measure an error that does not exist | Nello |
| **HaMeR camera.** It assumes a fake focal length and the image center | Convert to the real camera with `K`: `tz = 2·f / (side·s)` | Nello |
| **Quaternions.** `q` and `−q` are the same rotation | Align the sign before the MSE | Francesco |
| **Depth from a crop.** The crop alone does not tell where the hand is in the image | Concatenate `bbox_info` to the features | Francesco |

### Saving compute

- **Contacts once per time step, not per image.** The hand-object geometry is the same in the 8 cameras (checked on one scene: differences below 0.003 mm) and `pose.npz` already has the poses of the whole scene. This takes about 7,300 computations instead of 58,000. Save the distances, not only 0/1, so that the threshold can change for free.
- **Precomputed features.** The encoder is frozen, so Nello extracts the 1280-value vector of each image once (4 augmented versions for train, 1 for val and test). Francesco and Alessio then train the heads in minutes, without using the GPU quota.
- **Free Google Drive has 15 GB.** Dataset (12), HaMeR (6) and YCB models (1.4) do not fit. Download them on Colab every time, and save only crops, labels, features and trained weights to Drive.

## 5. Tasks

"pd" = person-days. The dependencies are what is needed to **finish** a task: it can start earlier, with fake data or a few scenes.

### Everyone

| ID | Task | pd | When |
|---|---|---|---|
| S0 | Common setup. **Code: done on 30 Dec.** Personal steps in the README: MANO registration, GitHub token, W&B account, run `00_setup.ipynb` | 0.5 | 30–31 Dec |
| L | One literature topic each: Alessio *HOI tasks*, Riccardo *representations*, Francesco *metrics*, Nello *losses* | 1 | by 13 Jan |
| W | Writing one's own part of the report | 1.5 | 21–25 Jan |
| Z | Cross-review and reproducibility test | 0.5 | 26–27 Jan |

### Alessio: data and ContactNet

| ID | Task | pd | When | Depends on |
|---|---|---|---|---|
| A1 | CSV index of all frames (scene, camera, hand side, object) and validity filters | 2 | 2–4 Jan | S0 |
| A2 | Balanced split by scene; list saved in the repo | 0.5 | 4 Jan | A1 |
| A3 | Crops saved to disk, mirroring, `bbox_info` | 2 | 4–6 Jan | A1, R1 |
| A4 | `Dataset`, `DataLoader`, augmentation | 1 | 7 Jan | A3, R2 |
| A5 | ContactNet: MLP → 778 logits, `BCEWithLogitsLoss`, frozen backbone and pose heads | 2.5 | 9–17 Jan | N6, R2, F4 (v1) |
| A6 | Table 3 (Precision, Recall, F1, IoU), contact figure, architecture diagram | 1.5 | 18–20 Jan | A5 |

### Riccardo: geometry and visualization

| ID | Task | pd | When | Depends on |
|---|---|---|---|---|
| R1 | Ground-truth meshes and joints from `pose_m`; check against `joint_3d`; mirroring | 1.5 | 2–3 Jan | S0 |
| R2 | Point-to-surface distance, active object, contact labels | 2 | 4–6 Jan | R1 |
| R3 | Inspection notebook: RGB, depth, joints, object axes (Figure 2), filter statistics | 1.5 | 7–8 Jan | A1, R2 |
| R4 | ADD and PD | 1 | 9 Jan | R1 |
| R5 | Rendering of hand and object meshes with α = 0.65, ground truth next to the prediction (Figure 4) | 2 | 10–13 Jan | R1 |
| R6 | Qualitative gallery with diagnosis: misalignment, occlusions, depth, interpenetration | 1.5 | 18–20 Jan | R5, F4 |

### Nello: HaMeR

| ID | Task | pd | When | Depends on |
|---|---|---|---|---|
| N1 | HaMeR on Colab without the detector (only the demo needs ViTPose and detectron2); speed and memory on a T4 | 2 | 2–4 Jan | S0 |
| N2 | Pretrained inference, real camera, fingertips | 1.5 | 4–6 Jan | N1 |
| N3 | HaMeR training on DexYCB: 3D and 2D losses of the paper, without the adversarial one (it is meant for images with 2D keypoints only) | 2 | 7–9 Jan | A4 |
| N6 | Feature extraction with the frozen encoder for all splits | 1 | 8 Jan | A4, N1 |
| N4 | Training runs, model selection on validation | 1.5 | 10–13 Jan | N3 |
| N5 | Table 1 and discussion of pretrained vs trained | 0.5 | 14–15 Jan | N4, F1 |
| N7 | One notebook that reproduces all the tables, final README and `requirements.txt` | 1 | 18–20 Jan | F5 |

### Francesco: HOI model and evaluation

| ID | Task | pd | When | Depends on |
|---|---|---|---|---|
| F1 | The 8 hand metrics, tested on known cases | 1.5 | 2–3 Jan | S0 |
| F2 | `HOIModel`, tried on `fake_batch()` | 1.5 | 4–5 Jan | S0 |
| F3 | Loss, `train.py`, W&B logging; overfitting test on a single batch | 1.5 | 5–7 Jan | F2 |
| F4 | Training v1 (by 13 Jan), then search of learning rate, batch size and loss weights on validation | 2.5 | 9–17 Jan | N6, F3 |
| F5 | `eval.py` and Table 2 | 1 | 18 Jan | F4, R4, N2 |
| F6 | Error analysis: hand or object, translation or rotation, per object | 1 | 19–20 Jan | F5 |
| F7 | HOI architecture diagram | 0.5 | 20 Jan | F4 |

### Workload

| | Own tasks | Common | Total |
|---|---|---|---|
| Alessio | 9.5 | 3.5 | **13** |
| Riccardo | 9.5 | 3.5 | **13** |
| Nello | 9.5 | 3.5 | **13** |
| Francesco | 9.5 | 3.5 | **13** |

## 6. The models in detail

**HOI (Part 3)**

```
crop 256×256 → HaMeR ViT-H (frozen) → average pooling → 1280
[1280 + bbox_info] → shared projection → z (512)

head 1 (MLP)  z                    → MANO rotations (16×6), β (10), hand translation (3)
head 2 (MLP)  z                    → 21 joints relative to the wrist (21×3)
head 3 (MLP)  z + object embedding → object translation (3), normalized quaternion (4)
```

```
L = λ1·L_mesh + λ2·L_joints + λ3·L_hand_trans + λ4·L_obj_trans + λ5·L_obj_rot + λ6·L_relative

L_mesh     = MSE on the MANO rotations + MSE on the vertices relative to the wrist
L_relative = MSE on (object translation − hand translation)
```

**ContactNet (extension)**: `frozen z → MLP → 778 logits`. Parameters to describe in the report: 5 mm threshold, type of distance, MLP size, probability threshold chosen on validation. We start with plain BCE; if the recall is close to zero we add `pos_weight` (class imbalance is the topic of paper [8]).

**HaMeR (Part 2)**: the whole model has 671 million parameters. Weights, gradients and AdamW states take about 10.7 GB of the roughly 15 available on a T4. Nello first tries full training with mixed precision, gradient checkpointing and a small batch; **if it does not fit or is too slow, we freeze the backbone and train only the decoder** (transfer learning, Lab 5), and we state it in the report.

## 7. Sync points

Every Wednesday, after the meeting with the TA (17:00–18:00).

| Date | What must be ready | Decision to make |
|---|---|---|
| **Wed 6 Jan** | Index and split; verified true meshes; contacts; HaMeR runs; metrics and model work on fake data | Full HaMeR training or decoder only |
| **Wed 13 Jan** | HOI v1 trained; HaMeR trained; rendering ready; literature | Do we need plan B for the HOI model? |
| **Wed 20 Jan** | Final Tables 1, 2 and 3 and figures. **Models frozen: no new experiments** | – |
| **Wed 27 Jan** | Complete report; repo re-run from scratch by someone who did not write it | Submission |

**Critical path:** A1 → A3 → A4 → N6 → F4 → F5. A delay here delays everyone. If the crops are not ready on 6 January, Riccardo helps Alessio and postpones R3.

## 8. Risks and plan B

| Risk | Signal | What we do |
|---|---|---|
| HOI does not beat the Baseline | v1 on 13 January | 1) Tune the λ weights. 2) Replace average pooling with the pretrained HaMeR decoder, i.e. the "Transformer Head" of Figure 3. Francesco and Nello, by 17 January |
| Colab GPU quota | Interrupted sessions | Checkpoint to Drive at every epoch. Only Nello has a heavy training: the others train on precomputed features, and can take over some of the HaMeR runs |
| The TA does not answer during the holidays | No answer by 6 January | We go on with the defaults of section 2, stated in the report |
| Unreliable PD on `large_marker`, the only mesh that stays open | PD of the ground truth not close to zero | Use the sign of the normals for that object |
| HaMeR epochs take too long | Measurement in N1 | Use one frame out of two, in train only |

## 9. Questions for the TA

6 of our 11 original questions are still open (message ready to paste). The PDF, the Q&A, the presentation or the DexYCB and HaMeR code already answer the others.

> Hi Stephany, a few quick questions about the HOI project:
>
> 1. Frames without hand-object contact: can we exclude them from train, val and test?
> 2. Table 1, "HaMeR": is fine-tuning from the pretrained checkpoint okay, or should it be trained from scratch? If full training does not fit on Colab, can we freeze the ViT backbone?
> 3. Table 2: are the joint metrics computed from the joint head or from the MANO mesh? Is RRV relative to the wrist?
> 4. Is PD the maximum or the mean penetration depth per frame?
> 5. Can we also give the model the crop position and scale (from the camera intrinsics), to recover global translation?
> 6. What are the submission deadline, the report template and the page limit?

## 10. Report

| Section | Author |
|---|---|
| Literature (4 topics of the PDF) | One each |
| Dataset, split, augmentation | Alessio |
| Inspection, active object, qualitative results | Riccardo |
| HaMeR, Table 1 and discussion | Nello |
| HOI model, Table 2, error analysis | Francesco |
| ContactNet, Table 3, diagram | Alessio |
| Introduction and conclusions | Nello and Riccardo |

Limitation to state: we use a single subject and 8 fixed cameras, so the results say nothing about new people or environments. The pretrained HaMeR has already seen our training scenes, but not the test ones.

## 11. Final check: requirements of the PDF

| Requirement | Task |
|---|---|
| Literature: taxonomy, representations, metrics, losses | L |
| 80/10/10 split | A2 |
| Dataset class and efficient loading | A3, A4 |
| Inspection of the batches (Figure 2) | R3 |
| Active object and frames without contact | R2 |
| Data augmentation | A4 |
| Pretrained and trained HaMeR, Table 1, discussion | N2–N5 |
| HOI model: frozen encoder, pooling, 3 heads | F2 |
| Multi-task loss | F3 |
| 10 metrics, Table 2 | F1, R4, F5 |
| Analysis of the error sources | F6 |
| Qualitative results (Figure 4) | R5, R6 |
| One extension: contact maps, Table 3, diagram, parameters | R2, A5, A6 |
| Reproducible code and report | N7, W, Z |

**Left out on purpose:** other extensions, hand detectors, depth as input, temporal models, interfaces or demos.
