"""Unit and real-data tests for DexYCB MANO reconstruction (Task R1)."""

import numpy as np
import pytest
import torch

from data.contract import check_batch
from utils.constants import (
    CROP_SIZE,
    DEXYCB_DIR,
    JOINT_NAMES,
    MANO_DIR,
    NUM_JOINTS,
    NUM_MANO_ROTATIONS,
    NUM_VERTICES,
    SUBJECT,
    WRIST,
)
from utils.geometry import mirror_sample
from utils.mano import (
    MANO_TO_DEXYCB_JOINTS,
    check_vertex_correspondence,
    get_mano_faces,
    load_mano_layer,
    mano_forward_dexycb,
    pca_pose_to_rotmats,
    verify_on_dexycb,
)

_HAS_MANO = (MANO_DIR / "MANO_RIGHT.pkl").exists() and (MANO_DIR / "MANO_LEFT.pkl").exists()
_HAS_DEXYCB = (DEXYCB_DIR / SUBJECT).exists() and any((DEXYCB_DIR / SUBJECT).glob("*/meta.yml"))


def test_mano_to_dexycb_joint_mapping():
    assert len(MANO_TO_DEXYCB_JOINTS) == NUM_JOINTS == len(JOINT_NAMES)
    assert sorted(MANO_TO_DEXYCB_JOINTS) == list(range(NUM_JOINTS))
    assert MANO_TO_DEXYCB_JOINTS[WRIST] == 0
    # Fingertips appended at indices 16..20 map to thumb/index/middle/ring/little tips
    assert [MANO_TO_DEXYCB_JOINTS[i] for i in (4, 8, 12, 16, 20)] == [16, 17, 18, 19, 20]


@pytest.mark.skipif(not _HAS_MANO, reason="MANO files not prepared in dataset/mano")
@pytest.mark.parametrize("is_right", [True, False])
def test_mano_forward_shapes_and_properties(is_right):
    rng = np.random.default_rng(0)
    pose_single = rng.normal(scale=0.1, size=(51,)).astype(np.float32)
    pose_single[48:51] = [0.02, -0.03, 0.85]
    betas = rng.normal(scale=0.5, size=(10,)).astype(np.float32)

    out = mano_forward_dexycb(pose_single, betas, is_right=is_right)
    assert out["verts"].shape == (NUM_VERTICES, 3)
    assert out["joints"].shape == (NUM_JOINTS, 3)
    assert out["hand_rot"].shape == (NUM_MANO_ROTATIONS, 3, 3)
    assert out["hand_trans"].shape == (3,)
    assert all(v.dtype == torch.float32 and torch.isfinite(v).all() for v in out.values())
    assert torch.allclose(out["hand_trans"], out["joints"][WRIST], atol=1e-6)

    R = out["hand_rot"]
    eye = torch.eye(3).expand_as(R)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-5)
    assert (torch.linalg.det(R) > 0.999).all()

    # Batched forward matches single-frame forward
    pose_batch = np.stack([pose_single, pose_single * 0.5], axis=0)
    out_b = mano_forward_dexycb(pose_batch, betas, is_right=is_right)
    assert out_b["verts"].shape == (2, NUM_VERTICES, 3)
    assert torch.allclose(out_b["verts"][0], out["verts"], atol=1e-5)
    assert torch.allclose(out_b["joints"][0], out["joints"], atol=1e-5)

    faces = get_mano_faces(is_right=is_right)
    assert faces.shape == (1538, 3) and faces.dtype == np.int64


@pytest.mark.skipif(not _HAS_MANO, reason="MANO files not prepared in dataset/mano")
@pytest.mark.parametrize("is_right", [True, False])
def test_pca_pose_to_rotmats_consistency(is_right):
    rng = np.random.default_rng(42)
    pose_m = rng.normal(scale=0.15, size=(3, 51)).astype(np.float32)
    pose_m[:, 48:51] = [0.0, 0.0, 0.8]
    betas = np.zeros(10, dtype=np.float32)

    rot_51 = pca_pose_to_rotmats(pose_m, is_right=is_right)
    rot_48 = pca_pose_to_rotmats(pose_m[:, :48], is_right=is_right)
    assert torch.allclose(rot_51, rot_48, atol=1e-7)

    out = mano_forward_dexycb(pose_m, betas, is_right=is_right)
    assert torch.allclose(out["hand_rot"], rot_51, atol=1e-7)

    # Feeding hand_rot directly into MANOLayer reproduces identical vertices
    layer = load_mano_layer(is_right=is_right)
    layer_out = layer(
        betas=torch.zeros(3, 10),
        global_orient=rot_51[:, :1],
        hand_pose=rot_51[:, 1:],
    )
    verts_direct = layer_out.vertices + torch.from_numpy(pose_m[:, 48:51])[:, None, :]
    assert torch.allclose(verts_direct, out["verts"], atol=1e-6)


@pytest.mark.skipif(not _HAS_MANO, reason="MANO files not prepared in dataset/mano")
def test_left_right_vertex_correspondence():
    corr = check_vertex_correspondence()
    assert corr["exact_index_match_ratio"] > 0.99, f"Unexpected vertex mismatch: {corr}"
    assert corr["mean_diff_mm"] < 5.0, f"Large mean left-right template diff: {corr}"


@pytest.mark.skipif(not _HAS_MANO, reason="MANO files not prepared in dataset/mano")
def test_mirrored_mano_batch_passes_check_batch():
    rng = np.random.default_rng(123)
    samples = []
    for i, is_right in enumerate((True, False, True, False)):
        pose = rng.normal(scale=0.1, size=(51,)).astype(np.float32)
        pose[48:51] = [0.01 * i, -0.02, 0.85]
        betas = rng.normal(scale=0.2, size=(10,)).astype(np.float32)
        hand = mano_forward_dexycb(pose, betas, is_right=is_right)
        sample = {
            "image": torch.randn(3, CROP_SIZE, CROP_SIZE),
            "K": torch.tensor([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]]),
            "bbox_info": torch.tensor([0.1, -0.05, 0.25]),
            "is_right": torch.tensor(is_right, dtype=torch.bool),
            "obj_id": torch.tensor(i, dtype=torch.int64),
            "obj_rot": torch.tensor([1.0, 0.0, 0.0, 0.0]),
            "obj_trans": hand["hand_trans"] + torch.tensor([0.02, 0.0, 0.0]),
            "contact": torch.ones(NUM_VERTICES, dtype=torch.float32),
            "frame_id": f"test_scene/cam/{i:06d}",
            **hand,
        }
        if not is_right:
            sample = mirror_sample(sample)
        samples.append(sample)

    batch = {
        k: (torch.stack([s[k] for s in samples]) if torch.is_tensor(samples[0][k]) else [s[k] for s in samples])
        for k in samples[0]
    }
    check_batch(batch)


@pytest.mark.skipif(not (_HAS_MANO and _HAS_DEXYCB), reason="Requires MANO and DexYCB subject01")
def test_real_dexycb_joints_under_1mm():
    summary = verify_on_dexycb(num_scenes=4, frames_per_scene=3, max_err_mm=1.0)
    assert summary["right"]["worst_mm"] < 1.0
    assert summary["left"]["worst_mm"] < 1.0
