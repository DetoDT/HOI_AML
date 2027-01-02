import json

import cv2
import numpy as np
import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader

import utils.constants as C
from data.contract import check_batch
from data.dexycb import DexYCBDataset
from data.prepare import OBJ_IDS, PAIRS, build_crops, build_index, crop_hand, is_valid_frame, load_index, make_split

J3D = np.full((1, C.NUM_JOINTS, 3), [0.0, 0.0, 0.85], dtype=np.float32)
J2D = np.full((1, C.NUM_JOINTS, 2), [320.0, 240.0], dtype=np.float32)
K = np.array([[615.0, 0, 320.0], [0, 615.0, 240.0], [0, 0, 1.0]], dtype=np.float32)


def test_is_valid_frame():
    assert is_valid_frame(J3D, J2D) == (True, True)
    assert is_valid_frame(-np.ones_like(J3D), -np.ones_like(J2D)) == (False, False)  # no hand

    partly_out = np.full_like(J2D, -10.0)
    partly_out[0, 5] = [C.IMAGE_WIDTH - 1, C.IMAGE_HEIGHT - 1]
    assert is_valid_frame(J3D, partly_out) == (True, True)
    assert is_valid_frame(J3D, np.full_like(J2D, [C.IMAGE_WIDTH, 100.0])) == (True, False)

    nan = J3D.copy()
    nan[0, 0, 0] = np.nan
    assert is_valid_frame(nan, J2D) == (False, True)
    assert is_valid_frame(np.full_like(J3D, [0.0, 0.0, 5.0]), J2D) == (False, True)


def write_scene(root, name, ycb_ids, grasp_ind, side, joints, with_media=False):
    scene = root / name
    scene.mkdir(parents=True)
    meta = {"ycb_ids": ycb_ids, "ycb_grasp_ind": grasp_ind, "mano_sides": [side],
            "mano_calib": ["20200709_subject-01_right"], "num_frames": len(joints)}
    (scene / "meta.yml").write_text(yaml.safe_dump(meta))
    pose_m = np.full((1, 51), 0.1, dtype=np.float32)
    pose_y = np.broadcast_to(np.hstack([np.eye(3), [[0.05], [-0.02], [0.85]]]), (len(ycb_ids), 3, 4)).astype(np.float32)
    for serial in C.SERIALS:
        (scene / serial).mkdir()
        for frame, (j3d, j2d) in enumerate(joints):
            np.savez(scene / serial / f"labels_{frame:06d}.npz", joint_3d=j3d, joint_2d=j2d, pose_m=pose_m, pose_y=pose_y)
            if with_media:
                img = np.zeros((C.IMAGE_HEIGHT, C.IMAGE_WIDTH, 3), dtype=np.uint8)
                img[:, :C.IMAGE_WIDTH // 2] = [20, 40, 220]  # red on the left half to verify mirroring
                cv2.imwrite(str(scene / serial / f"color_{frame:06d}.jpg"), img)


def test_build_index(tmp_path):
    subject = tmp_path / "subject"
    no_hand, outside = -np.ones_like(J3D), np.full_like(J2D, 900.0)
    write_scene(subject, "20200709_140000", [1, 20], 1, "right", [(J3D, J2D), (no_hand, J2D)])
    write_scene(subject, "20200709_140500", [20, 4], 0, "left", [(J3D, outside), (J3D, J2D)])
    write_scene(subject, "20200709_141000", [1, 2], 0, "right", [(J3D, J2D)])

    build_index(subject, tmp_path / "index.csv", workers=2)
    df = load_index(tmp_path / "index.csv")

    assert len(df) == 5 * len(C.SERIALS)
    assert df.frame_id[0] == f"20200709_140000/{C.SERIALS[0]}/000000"
    scenes = df.groupby("scene")[["obj_id", "trial", "is_right"]].first()
    assert scenes.loc["20200709_140000"].tolist() == [C.YCB_ID_TO_OBJ_ID[20], 1, True]
    assert scenes.loc["20200709_140500"].tolist() == [C.YCB_ID_TO_OBJ_ID[20], 2, False]
    assert scenes.loc["20200709_141000"].tolist() == [C.YCB_ID_TO_OBJ_ID[1], 1, True]
    assert (~df.valid_3d).sum() == len(C.SERIALS)
    assert (df.valid_3d & ~df.valid_2d).sum() == len(C.SERIALS)
    assert df.is_valid.sum() == 3 * len(C.SERIALS)


def test_make_split():
    # 20 objects x 5 trials. Fifth trials: right hand for the first object of each pair
    first_of_pair = {OBJ_IDS[a] for a, _ in PAIRS}
    index = pd.DataFrame([
        {"scene": f"{obj:02d}_{trial}", "obj_id": obj, "trial": trial, "is_valid": True,
         "is_right": trial < 3 or (trial == 5 and obj in first_of_pair)}
        for obj in range(20) for trial in range(1, 6)
    ])
    split = make_split(index)

    assert [len(split[k]) for k in ("train", "val", "test")] == [80, 10, 10]
    assert len(set().union(*split.values())) == 100
    assert all(s.endswith("_5") for s in split["val"] + split["test"])

    val_objs = {int(s.split("_")[0]) for s in split["val"]}
    for a, b in PAIRS:  # each pair is split between val and test
        assert (OBJ_IDS[a] in val_objs) != (OBJ_IDS[b] in val_objs)
    right = index.set_index("scene").is_right
    assert right[split["val"]].sum() == right[split["test"]].sum() == 5


def test_crop_hand_geometry():
    j2d = np.array([[280.0, 200.0], [360.0, 260.0]], dtype=np.float32)  # center (320, 230), max span 80
    crop, bbox = crop_hand(np.zeros((C.IMAGE_HEIGHT, C.IMAGE_WIDTH, 3), dtype=np.uint8), j2d, K, scale=2.0)
    assert crop.shape == (C.CROP_SIZE, C.CROP_SIZE, 3)
    assert np.allclose(bbox, [0.0, -10.0 / 615.0, 160.0 / 615.0])


def test_pipeline_a1_a3_a4_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "SERIALS", C.SERIALS[:2])
    monkeypatch.setattr("data.prepare.load_intrinsics", lambda _: K)
    monkeypatch.setattr("data.prepare.load_betas", lambda _: np.zeros(10, dtype=np.float32))

    def fake_mano(pose_m, betas, is_right, device="cpu"):
        n = pose_m.shape[0]
        trans = torch.tensor([[0.1, -0.05, 0.85]]).repeat(n, 1)
        joints = trans[:, None].repeat(1, C.NUM_JOINTS, 1) + 0.02
        joints[:, C.WRIST] = trans
        return {"verts": trans[:, None].repeat(1, C.NUM_VERTICES, 1), "joints": joints,
                "hand_rot": torch.eye(3).view(1, 1, 3, 3).repeat(n, C.NUM_MANO_ROTATIONS, 1, 1), "hand_trans": trans}
    monkeypatch.setattr("data.prepare.mano_forward_dexycb", fake_mano)

    subject, contacts, out_dir = tmp_path / "subject", tmp_path / "contacts", tmp_path / "prepared"
    j2d = np.array([[[280.0, 200.0]] * 10 + [[360.0, 280.0]] * 11], dtype=np.float32)
    write_scene(subject, "scene_r", [1, 20], 0, "right", [(J3D, j2d), (J3D, j2d)], with_media=True)
    write_scene(subject, "scene_l", [1, 19, 20], 2, "left", [(J3D, j2d), (J3D, j2d)], with_media=True)

    # Frame 0 has contact on YCB 20 (obj_id=18); frame 1 has no contact and must be dropped
    contacts.mkdir()
    dists = np.full((2, C.NUM_VERTICES), 0.05, dtype=np.float32)
    dists[0, :10] = 0.002
    for name in ("scene_r", "scene_l"):
        np.savez(contacts / f"{name}.npz", distances=dists, active_obj_id=np.array([C.YCB_ID_TO_OBJ_ID[20], -1]),
                 has_contact=np.array([True, False]), min_dist=np.array([0.002, 0.05], dtype=np.float32))

    index_path, splits_path = tmp_path / "index.csv", tmp_path / "splits.json"
    build_index(subject, index_path, workers=1)
    splits_path.write_text(json.dumps({"train": ["scene_r"], "val": ["scene_l"], "test": []}))
    build_crops(subject, index_path, splits_path, contacts, out_dir, device="cpu")

    for split, expected_right in (("train", True), ("val", False)):
        ds = DexYCBDataset(split, out_dir, augment=False)
        assert len(ds) == 2
        batch = next(iter(DataLoader(ds, batch_size=2)))
        check_batch(batch)
        assert (batch["is_right"] == expected_right).all()
        assert (batch["obj_id"] == C.YCB_ID_TO_OBJ_ID[20]).all()
        assert (batch["contact"].sum(dim=1) == 10).all()

    # Left hand: 3D x-coordinates and saved crop are both mirrored
    val_sample = DexYCBDataset("val", out_dir, augment=False)[0]
    assert val_sample["hand_trans"][0] < 0 and val_sample["obj_trans"][0] < 0
    saved = cv2.imread(str(out_dir / "crops" / f"{val_sample['frame_id']}.jpg"))
    assert saved[:, -10:, 2].mean() > saved[:, :10, 2].mean()
