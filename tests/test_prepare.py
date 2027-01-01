import numpy as np
import pandas as pd
import yaml

from data.prepare import OBJ_IDS, PAIRS, build_index, is_valid_frame, load_index, make_split
from utils.constants import IMAGE_HEIGHT, IMAGE_WIDTH, NUM_JOINTS, SERIALS, YCB_ID_TO_OBJ_ID

J3D = np.full((1, NUM_JOINTS, 3), [0.0, 0.0, 0.85], dtype=np.float32)
J2D = np.full((1, NUM_JOINTS, 2), [320.0, 240.0], dtype=np.float32)


def test_is_valid_frame():
    assert is_valid_frame(J3D, J2D) == (True, True)
    assert is_valid_frame(-np.ones_like(J3D), -np.ones_like(J2D)) == (False, False)  # no hand

    partly_out = np.full_like(J2D, -10.0)
    partly_out[0, 5] = [IMAGE_WIDTH - 1, IMAGE_HEIGHT - 1]
    assert is_valid_frame(J3D, partly_out) == (True, True)
    assert is_valid_frame(J3D, np.full_like(J2D, [IMAGE_WIDTH, 100.0])) == (True, False)

    nan = J3D.copy()
    nan[0, 0, 0] = np.nan
    assert is_valid_frame(nan, J2D) == (False, True)
    assert is_valid_frame(np.full_like(J3D, [0.0, 0.0, 5.0]), J2D) == (False, True)


def write_scene(root, name, ycb_ids, grasp_ind, side, joints):
    scene = root / name
    scene.mkdir(parents=True)
    meta = {"ycb_ids": ycb_ids, "ycb_grasp_ind": grasp_ind, "mano_sides": [side],
            "mano_calib": ["20200709_subject-01_right"], "num_frames": len(joints)}
    (scene / "meta.yml").write_text(yaml.safe_dump(meta))
    for serial in SERIALS:
        (scene / serial).mkdir()
        for frame, (j3d, j2d) in enumerate(joints):
            np.savez(scene / serial / f"labels_{frame:06d}.npz", joint_3d=j3d, joint_2d=j2d)


def test_build_index(tmp_path):
    subject = tmp_path / "subject"
    no_hand, outside = -np.ones_like(J3D), np.full_like(J2D, 900.0)
    write_scene(subject, "20200709_140000", [1, 20], 1, "right", [(J3D, J2D), (no_hand, J2D)])
    write_scene(subject, "20200709_140500", [20, 4], 0, "left", [(J3D, outside), (J3D, J2D)])
    write_scene(subject, "20200709_141000", [1, 2], 0, "right", [(J3D, J2D)])

    build_index(subject, tmp_path / "index.csv", workers=2)
    df = load_index(tmp_path / "index.csv")

    assert len(df) == 5 * len(SERIALS)
    assert df.frame_id[0] == f"20200709_140000/{SERIALS[0]}/000000"
    scenes = df.groupby("scene")[["obj_id", "trial", "is_right"]].first()
    assert scenes.loc["20200709_140000"].tolist() == [YCB_ID_TO_OBJ_ID[20], 1, True]
    assert scenes.loc["20200709_140500"].tolist() == [YCB_ID_TO_OBJ_ID[20], 2, False]
    assert scenes.loc["20200709_141000"].tolist() == [YCB_ID_TO_OBJ_ID[1], 1, True]
    assert (~df.valid_3d).sum() == len(SERIALS)
    assert (df.valid_3d & ~df.valid_2d).sum() == len(SERIALS)
    assert df.is_valid.sum() == 3 * len(SERIALS)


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

    obj_of = lambda s: int(s.split("_")[0])
    for a, b in PAIRS:  # each pair is split between val and test
        val_objs = {obj_of(s) for s in split["val"]}
        assert (OBJ_IDS[a] in val_objs) != (OBJ_IDS[b] in val_objs)

    right = index.set_index("scene").is_right
    assert right[split["val"]].sum() == right[split["test"]].sum() == 5
