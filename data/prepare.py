"""Prepare DexYCB subject 01: frame index (A1), scene split (A2) and crops (A3).

Run from the root of the repository:
    python -m data.prepare index                                # -> dataset/index.csv
    python -m data.prepare split                                # -> data/splits.json
    python -m data.prepare crops --contacts-dir <contacts_dir>  # -> dataset/prepared/
"""

import argparse
import itertools
import json
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from tqdm import tqdm

import utils.constants as C
from data.dexycb import PREPARED_DIR
from utils.calibration import load_betas, load_intrinsics
from utils.geometry import mirror_image, mirror_sample, rotmat_to_quat
from utils.mano import mano_forward_dexycb

INDEX_PATH = C.DATASET_DIR / "index.csv"
SPLITS_PATH = C.ROOT / "data" / "splits.json"
CONTACTS_DIR = C.DATASET_DIR / "contacts"
CROP_SCALE = 2.0

# "002_master_chef_can" -> "master_chef_can" -> obj_id
OBJ_IDS = {name.split("_", 1)[1]: C.YCB_ID_TO_OBJ_ID[ycb_id] for ycb_id, name in C.YCB_CLASSES.items()}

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
    valid_3d = bool(np.isfinite(j3d).all() and not (j3d == -1).all() and 0.1 < j3d[C.WRIST, 2] < 3)
    inside = (j2d[:, 0] >= 0) & (j2d[:, 0] < C.IMAGE_WIDTH) & (j2d[:, 1] >= 0) & (j2d[:, 1] < C.IMAGE_HEIGHT)
    return valid_3d, bool(inside.any())


def scan_scene(scene_dir, meta, obj_id, trial):
    is_right, mano_calib = meta["mano_sides"][0] == "right", meta["mano_calib"][0]
    rows = []
    for serial in C.SERIALS:
        for frame in range(meta["num_frames"]):
            # np.load is lazy: only the two joint arrays are decompressed
            with np.load(scene_dir / serial / f"labels_{frame:06d}.npz") as label:
                valid_3d, valid_2d = is_valid_frame(label["joint_3d"], label["joint_2d"])
            rows.append({
                "frame_id": f"{scene_dir.name}/{serial}/{frame:06d}",
                "scene": scene_dir.name, "serial": serial, "frame": frame,
                "is_right": is_right, "obj_id": obj_id, "trial": trial,
                "mano_calib": mano_calib, "valid_3d": valid_3d, "valid_2d": valid_2d,
            })
    return rows


def build_index(subject_dir=C.DEXYCB_DIR / C.SUBJECT, out=INDEX_PATH, workers=8):
    """One row per (scene, camera, frame). Trials are numbered 1-5 per object, in time order."""
    tasks, trials = [], Counter()
    for scene_dir in sorted(p for p in subject_dir.iterdir() if (p / "meta.yml").exists()):
        meta = yaml.safe_load((scene_dir / "meta.yml").read_text())
        obj_id = C.YCB_ID_TO_OBJ_ID[meta["ycb_ids"][meta["ycb_grasp_ind"]]]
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


# A3: crops, mirroring and labels

def crop_hand(image, joint_2d, K, scale=CROP_SCALE):
    """Square crop centered on the 2D hand joints, plus bbox_info."""
    j2d = joint_2d.reshape(-1, 2)
    lo, hi = j2d.min(axis=0), j2d.max(axis=0)
    cx, cy = 0.5 * (lo + hi)
    side = max(float((hi - lo).max()), 1.0) * scale
    s = C.CROP_SIZE / side
    M = np.float32([[s, 0, C.CROP_SIZE / 2 - s * cx], [0, s, C.CROP_SIZE / 2 - s * cy]])
    crop = cv2.warpAffine(image, M, (C.CROP_SIZE, C.CROP_SIZE))
    bbox = np.float32([(cx - K[0, 2]) / K[0, 0], (cy - K[1, 2]) / K[1, 1], side / K[0, 0]])
    return crop, bbox


def prepare_scene(scene_dir, rows, contact_path, intrinsics, out_dir, scale=CROP_SCALE, device="cpu"):
    """Save 256x256 crops and return canonical right-hand labels for one scene."""
    meta = yaml.safe_load((scene_dir / "meta.yml").read_text())
    is_right = meta["mano_sides"][0] == "right"
    betas = load_betas(meta["mano_calib"][0])
    obj_to_pose = {C.YCB_ID_TO_OBJ_ID[y]: i for i, y in enumerate(meta["ycb_ids"]) if y in C.YCB_ID_TO_OBJ_ID}

    # Filter timesteps with contact once per scene (shared across all 8 cameras)
    with np.load(contact_path) as c:
        masks = c["distances"] <= C.CONTACT_THRESHOLD
        active_obj = c["active_obj_id"]
        keep = c["has_contact"] & np.isin(active_obj, list(obj_to_pose)) & masks.any(axis=1)
    rows = rows[keep[rows.frame.to_numpy()]]
    if rows.empty:
        return None

    def crop_camera(cam_group):
        serial, cam_rows = cam_group
        K = intrinsics[serial]
        crop_dir = out_dir / "crops" / scene_dir.name / serial
        crop_dir.mkdir(parents=True, exist_ok=True)
        items = []
        for row in cam_rows.itertuples(index=False):
            f = int(row.frame)
            obj_id = int(active_obj[f])
            with np.load(scene_dir / serial / f"labels_{f:06d}.npz") as lbl:
                j2d, pose_m, pose_y = lbl["joint_2d"][0], lbl["pose_m"][0], lbl["pose_y"][obj_to_pose[obj_id]]
            if np.allclose(pose_m, 0) or not (0.1 < pose_y[2, 3] < 3):
                continue
            img = cv2.imread(str(scene_dir / serial / f"color_{f:06d}.jpg"))
            assert img is not None, f"missing image for {row.frame_id}"
            crop, bbox = crop_hand(img, j2d, K, scale)
            cv2.imwrite(str(crop_dir / f"{f:06d}.jpg"), crop if is_right else mirror_image(crop), [cv2.IMWRITE_JPEG_QUALITY, 95])
            items.append((row.frame_id, K, bbox, obj_id, pose_m, pose_y, masks[f].astype(np.uint8)))
        return items

    with ThreadPoolExecutor(len(C.SERIALS)) as pool:
        records = [item for items in pool.map(crop_camera, rows.groupby("serial", sort=False)) for item in items]
    if not records:
        return None

    frame_ids, Ks, bboxes, obj_ids, pose_ms, pose_ys, contacts = zip(*records)
    pose_y = np.stack(pose_ys)
    hand = {k: v.cpu() for k, v in mano_forward_dexycb(np.stack(pose_ms), betas, is_right, device=device).items()}
    data = {
        "frame_id": list(frame_ids),
        "K": torch.from_numpy(np.stack(Ks)).float(),
        "bbox_info": torch.from_numpy(np.stack(bboxes)).float(),
        "is_right": torch.full((len(records),), is_right, dtype=torch.bool),
        "obj_id": torch.tensor(obj_ids, dtype=torch.int64),
        "obj_rot": rotmat_to_quat(pose_y[:, :3, :3]).float(),
        "obj_trans": torch.from_numpy(pose_y[:, :3, 3]).float(),
        "contact": torch.from_numpy(np.stack(contacts)),
        **hand,
    }
    return data if is_right else mirror_sample(data)


def build_crops(subject_dir=C.DEXYCB_DIR / C.SUBJECT, index_path=INDEX_PATH, splits_path=SPLITS_PATH,
                contacts_dir=CONTACTS_DIR, out_dir=PREPARED_DIR, scale=CROP_SCALE, device=None):
    """Generate 256x256 crops and <split>.pt label files in out_dir (A3)."""
    subject_dir, contacts_dir, out_dir = Path(subject_dir), Path(contacts_dir), Path(out_dir)
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")

    valid = load_index(index_path).query("is_valid")
    splits = json.loads(Path(splits_path).read_text())
    scene_to_split = {scene: name for name, scenes in splits.items() for scene in scenes}
    intrinsics = {s: load_intrinsics(s) for s in valid.serial.unique()}

    scenes = [(s, r) for s, r in valid.groupby("scene", sort=True) if (contacts_dir / f"{s}.npz").exists()]
    assert scenes, f"No contact files found in {contacts_dir}"

    by_split = {name: [] for name in splits}
    for scene, rows in tqdm(scenes, desc="Preparing crops", unit="scene"):
        data = prepare_scene(subject_dir / scene, rows, contacts_dir / f"{scene}.npz", intrinsics, out_dir, scale, device)
        if data is not None:
            by_split[scene_to_split[scene]].append(data)

    out_dir.mkdir(parents=True, exist_ok=True)
    for name, parts in by_split.items():
        if not parts:
            continue
        merged = {k: torch.cat([p[k] for p in parts]) for k in parts[0] if k != "frame_id"}
        merged["frame_id"] = [fid for p in parts for fid in p["frame_id"]]
        torch.save(merged, out_dir / f"{name}.pt")
        print(f"{name:5s}: {len(merged['frame_id'])} contact frames -> {out_dir / f'{name}.pt'}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("step", choices=("index", "split", "crops"))
    parser.add_argument("--index", type=Path, default=INDEX_PATH)
    parser.add_argument("--contacts-dir", type=Path, default=CONTACTS_DIR)
    parser.add_argument("--out-dir", type=Path, default=PREPARED_DIR)
    parser.add_argument("--scale", type=float, default=CROP_SCALE)
    args = parser.parse_args()

    if args.step == "index":
        build_index()
    elif args.step == "split":
        index = load_index(args.index)
        save_split(make_split(index), index)
    else:
        build_crops(index_path=args.index, contacts_dir=args.contacts_dir, out_dir=args.out_dir, scale=args.scale)
