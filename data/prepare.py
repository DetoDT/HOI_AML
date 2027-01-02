"""Prepare DexYCB subject 01: frame index (A1) and scene split (A2).

Run from the root of the repository:
    python -m data.prepare index   # -> dataset/index.csv
    python -m data.prepare split   # -> data/splits.json
"""

import argparse
import itertools
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pandas as pd
import yaml
from tqdm import tqdm

from utils.constants import (
    DATASET_DIR,
    DEXYCB_DIR,
    IMAGE_HEIGHT,
    IMAGE_WIDTH,
    ROOT,
    SERIALS,
    SUBJECT,
    WRIST,
    YCB_CLASSES,
    YCB_ID_TO_OBJ_ID,
)

INDEX_PATH = DATASET_DIR / "index.csv"
SPLITS_PATH = ROOT / "data" / "splits.json"

# "002_master_chef_can" -> "master_chef_can" -> obj_id
OBJ_IDS = {name.split("_", 1)[1]: YCB_ID_TO_OBJ_ID[ycb_id] for ycb_id, name in YCB_CLASSES.items()}

# Similar objects: the fifth trial of one goes to val, the other to test
PAIRS = (
    ("master_chef_can", "tomato_soup_can"),
    ("cracker_box", "sugar_box"),
    ("mustard_bottle", "bleach_cleanser"),
    ("tuna_fish_can", "potted_meat_can"),
    ("pudding_box", "gelatin_box"),
    ("bowl", "mug"),
    ("wood_block", "foam_brick"),
    ("banana", "large_marker"),
    ("scissors", "extra_large_clamp"),
    ("pitcher_base", "power_drill"),
)


# A1: frame index

def is_valid_frame(joint_3d, joint_2d):
    """Return (valid 3D joints, at least one 2D joint inside the image)."""
    j3d, j2d = joint_3d.reshape(-1, 3), joint_2d.reshape(-1, 2)
    valid_3d = bool(np.isfinite(j3d).all() and not (j3d == -1).all() and 0.1 < j3d[WRIST, 2] < 3)
    inside = (j2d[:, 0] >= 0) & (j2d[:, 0] < IMAGE_WIDTH) & (j2d[:, 1] >= 0) & (j2d[:, 1] < IMAGE_HEIGHT)
    return valid_3d, bool(inside.any())


def scan_scene(scene_dir, meta, obj_id, trial):
    rows = []
    for serial in SERIALS:
        for frame in range(meta["num_frames"]):
            # np.load is lazy: only the two joint arrays are decompressed
            with np.load(scene_dir / serial / f"labels_{frame:06d}.npz") as label:
                valid_3d, valid_2d = is_valid_frame(label["joint_3d"], label["joint_2d"])
            rows.append({
                "frame_id": f"{scene_dir.name}/{serial}/{frame:06d}",
                "scene": scene_dir.name,
                "serial": serial,
                "frame": frame,
                "is_right": meta["mano_sides"][0] == "right",
                "obj_id": obj_id,
                "trial": trial,
                "mano_calib": meta["mano_calib"][0],
                "valid_3d": valid_3d,
                "valid_2d": valid_2d,
            })
    return rows


def build_index(subject_dir=DEXYCB_DIR / SUBJECT, out=INDEX_PATH, workers=8):
    """One row per (scene, camera, frame). Trials are numbered 1-5 per object, in time order."""
    tasks, trials = [], Counter()
    for scene_dir in sorted(p for p in subject_dir.iterdir() if (p / "meta.yml").exists()):
        meta = yaml.safe_load((scene_dir / "meta.yml").read_text())
        obj_id = YCB_ID_TO_OBJ_ID[meta["ycb_ids"][meta["ycb_grasp_ind"]]]
        trials[obj_id] += 1
        tasks.append((scene_dir, meta, obj_id, trials[obj_id]))

    with ThreadPoolExecutor(workers) as pool:
        scenes = tqdm(pool.map(lambda task: scan_scene(*task), tasks), total=len(tasks))
        df = pd.DataFrame([row for rows in scenes for row in rows])
    df["is_valid"] = df.valid_3d & df.valid_2d

    out.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out, index=False)
    print(f"{len(tasks)} scenes, {len(df)} frames: {(~df.valid_3d).sum()} without 3D joints, "
          f"{(df.valid_3d & ~df.valid_2d).sum()} outside the image, {df.is_valid.sum()} valid -> {out}")
    return df


def load_index(path=INDEX_PATH):
    return pd.read_csv(path, dtype={"scene": str, "serial": str})


# A2: split by scene

def make_split(index):
    """Train: trials 1-4 (80 scenes). Val and test: the 20 fifth trials, one per pair each.

    Tries all 2^10 ways to assign the pairs and keeps the one with the most balanced
    right/left hands between val and test, then the most balanced number of valid frames.
    """
    scenes = index.groupby("scene").agg(
        obj_id=("obj_id", "first"), trial=("trial", "first"),
        is_right=("is_right", "first"), frames=("is_valid", "sum"),
    )
    assert (scenes.groupby("obj_id").size() == 5).all(), "every object needs 5 trials"

    fifth = scenes[scenes.trial == 5].reset_index().set_index("obj_id")
    first = fifth.loc[[OBJ_IDS[a] for a, _ in PAIRS]]
    second = fifth.loc[[OBJ_IDS[b] for _, b in PAIRS]]
    # Row i: how much (right hands, frames) val gains over test if first[i] goes to val
    diff = first[["is_right", "frames"]].to_numpy(int) - second[["is_right", "frames"]].to_numpy(int)

    signs = min(itertools.product((1, -1), repeat=len(PAIRS)), key=lambda s: tuple(abs(np.array(s) @ diff)))
    to_val = np.array(signs) == 1
    return {
        "train": sorted(scenes.index[scenes.trial < 5]),
        "val": sorted([*first.scene[to_val], *second.scene[~to_val]]),
        "test": sorted([*first.scene[~to_val], *second.scene[to_val]]),
    }


def save_split(split, index, out=SPLITS_PATH):
    out.write_text(json.dumps(split, indent=2) + "\n")
    valid = index[index.is_valid]
    for name, scenes in split.items():
        rows = valid[valid.scene.isin(scenes)]
        n_right = rows.groupby("scene").is_right.first().sum()
        print(f"{name:5s}: {len(scenes)} scenes ({n_right} right hand), {len(rows)} valid frames")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("index", "split"))
    if parser.parse_args().step == "index":
        build_index()
    else:
        index = load_index()
        save_split(make_split(index), index)
