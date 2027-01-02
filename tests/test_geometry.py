"""Offline unit tests for rotation/quaternion conversions and canonical mirroring (Task R1)."""

import math

import numpy as np
import torch

from data.contract import check_batch, fake_batch
from utils.geometry import (
    MIRROR_KEYS,
    axis_angle_to_rotmat,
    mirror_bbox_info,
    mirror_image,
    mirror_points,
    mirror_quaternion,
    mirror_rotmat,
    mirror_sample,
    quat_to_rotmat,
    rotmat_to_quat,
    unmirror_sample,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)


def _random_rotmats(shape, seed=0, dtype=torch.float64):
    g = torch.Generator().manual_seed(seed)
    aa = torch.randn(*shape, 3, generator=g, dtype=dtype) * 2.0
    return axis_angle_to_rotmat(aa)


def test_axis_angle_to_rotmat_identity_cardinals_and_random():
    # Zero and near-zero angles produce exact identity without NaNs
    zeros = torch.zeros(3, dtype=torch.float64)
    tiny = torch.tensor([1e-7, -2e-7, 3e-7], dtype=torch.float64)
    assert torch.allclose(axis_angle_to_rotmat(zeros), torch.eye(3, dtype=torch.float64), atol=1e-12)
    R_tiny = axis_angle_to_rotmat(tiny)
    assert torch.isfinite(R_tiny).all()
    assert torch.allclose(R_tiny @ R_tiny.T, torch.eye(3, dtype=torch.float64), atol=1e-10)

    # +90 deg about X maps (0, 1, 0) -> (0, 0, 1)
    Rx90 = axis_angle_to_rotmat(torch.tensor([math.pi / 2, 0.0, 0.0], dtype=torch.float64))
    expected_Rx90 = torch.tensor([[1.0, 0.0, 0.0], [0.0, 0.0, -1.0], [0.0, 1.0, 0.0]], dtype=torch.float64)
    assert torch.allclose(Rx90, expected_Rx90, atol=1e-6)

    # 180 deg about Z maps (1, 0, 0) -> (-1, 0, 0)
    Rz180 = axis_angle_to_rotmat(torch.tensor([0.0, 0.0, math.pi], dtype=torch.float64))
    expected_Rz180 = torch.diag(torch.tensor([-1.0, -1.0, 1.0], dtype=torch.float64))
    assert torch.allclose(Rz180, expected_Rz180, atol=1e-6)

    # Random batch satisfies SO(3)
    R = _random_rotmats((8, 16), seed=1)
    eye = torch.eye(3, dtype=R.dtype).expand_as(R)
    assert torch.allclose(R @ R.transpose(-1, -2), eye, atol=1e-6)
    assert torch.allclose(torch.linalg.det(R), torch.ones(8, 16, dtype=R.dtype), atol=1e-6)


def test_rotmat_quat_roundtrip_and_pi_edges():
    diag_axis = torch.tensor([1.0, 1.0, 0.0], dtype=torch.float64) / math.sqrt(2.0) * math.pi
    edges = axis_angle_to_rotmat(
        torch.stack(
            (
                torch.zeros(3, dtype=torch.float64),
                torch.tensor([math.pi, 0.0, 0.0], dtype=torch.float64),
                torch.tensor([0.0, math.pi, 0.0], dtype=torch.float64),
                torch.tensor([0.0, 0.0, math.pi], dtype=torch.float64),
                diag_axis,
            )
        )
    )
    R = torch.cat((edges, _random_rotmats((50,), seed=2)), dim=0)

    q = rotmat_to_quat(R)
    assert q.shape == (len(R), 4)
    assert torch.isfinite(q).all()
    assert torch.allclose(q.norm(dim=-1), torch.ones(len(R), dtype=R.dtype), atol=1e-6)
    assert (q[:, 0] >= -1e-7).all()

    R_rec = quat_to_rotmat(q)
    assert torch.allclose(R_rec, R, atol=1e-5)


def test_xyzw_wxyz_roundtrip():
    xyzw = torch.tensor([[0.1, 0.2, 0.3, 0.9], [-0.4, 0.5, -0.6, 0.4]])
    wxyz = xyzw_to_wxyz(xyzw)
    assert torch.equal(wxyz[:, 0], xyzw[:, 3])
    assert torch.equal(wxyz[:, 1:], xyzw[:, :3])
    assert torch.equal(wxyz_to_xyzw(wxyz), xyzw)


def test_mirror_rotmat_preserves_so3_and_matches_quaternion():
    R = _random_rotmats((16,), seed=3)
    q = rotmat_to_quat(R)

    R_mir = mirror_rotmat(R)
    q_mir = mirror_quaternion(q)

    # S @ R @ S preserves orthonormality and det = +1
    S = torch.diag(torch.tensor([-1.0, 1.0, 1.0], dtype=R.dtype))
    assert torch.allclose(R_mir, S @ R @ S, atol=1e-7)
    assert torch.allclose(torch.linalg.det(R_mir), torch.ones(16, dtype=R.dtype), atol=1e-6)

    # Quaternion mirroring matches matrix conjugation S @ R @ S exactly
    assert torch.allclose(quat_to_rotmat(q_mir), R_mir, atol=1e-5)

    # Exact involutions
    assert torch.allclose(mirror_rotmat(R_mir), R, atol=1e-12)
    assert torch.allclose(mirror_quaternion(q_mir), q, atol=1e-12)


def test_mirror_image_numpy_and_torch():
    img_hwc = np.arange(2 * 4 * 3, dtype=np.uint8).reshape(2, 4, 3)
    mir_hwc = mirror_image(img_hwc)
    assert mir_hwc.flags["C_CONTIGUOUS"]
    assert np.array_equal(mir_hwc[:, 0, :], img_hwc[:, -1, :])
    assert np.array_equal(mirror_image(mir_hwc), img_hwc)

    img_chw = torch.arange(3 * 2 * 4, dtype=torch.float32).reshape(3, 2, 4)
    mir_chw = mirror_image(img_chw)
    assert mir_chw.is_contiguous()
    assert torch.equal(mir_chw[:, :, 0], img_chw[:, :, -1])
    assert torch.equal(mirror_image(mir_chw), img_chw)

    img_bchw = torch.randn(4, 3, 8, 8)
    assert torch.equal(mirror_image(mirror_image(img_bchw)), img_bchw)


def test_mirror_sample_roundtrip_and_immutability():
    batch = fake_batch(batch_size=4, seed=42)
    snapshot = {k: (v.clone() if torch.is_tensor(v) else list(v)) for k, v in batch.items()}

    mirrored = mirror_sample(batch)
    # Input dictionary and tensors must not be mutated
    for k, v in snapshot.items():
        if torch.is_tensor(v):
            assert torch.equal(batch[k], v)

    # Mirrored batch still satisfies the shared data contract
    check_batch(mirrored)

    # Check individual field effects
    assert torch.equal(mirrored["bbox_info"][:, 0], -batch["bbox_info"][:, 0])
    assert torch.equal(mirrored["bbox_info"][:, 1:], batch["bbox_info"][:, 1:])
    assert torch.equal(mirrored["verts"][..., 0], -batch["verts"][..., 0])
    assert torch.equal(mirrored["K"], batch["K"])

    # Exact zero-error round-trip
    restored = mirror_sample(mirrored)
    for key in MIRROR_KEYS:
        assert torch.allclose(restored[key], batch[key], atol=1e-7), f"Round-trip failed for {key}"


def test_unmirror_sample_selective_batch_and_scalar():
    batch = fake_batch(batch_size=4, seed=7)
    batch["is_right"] = torch.tensor([True, False, True, False], dtype=torch.bool)

    unmirrored = unmirror_sample(batch)
    check_batch(unmirrored)

    # Right hands (0, 2) untouched; left hands (1, 3) mirrored
    for key in MIRROR_KEYS:
        assert torch.equal(unmirrored[key][0], batch[key][0]), f"right sample 0 altered for {key}"
        assert torch.equal(unmirrored[key][2], batch[key][2]), f"right sample 2 altered for {key}"
        expected_1 = mirror_sample({key: batch[key][1]})[key]
        expected_3 = mirror_sample({key: batch[key][3]})[key]
        assert torch.allclose(unmirrored[key][1], expected_1, atol=1e-7)
        assert torch.allclose(unmirrored[key][3], expected_3, atol=1e-7)

    # Double unmirror restores exact original batch
    restored = unmirror_sample(unmirrored)
    for key in MIRROR_KEYS:
        assert torch.allclose(restored[key], batch[key], atol=1e-7)

    # Scalar single-sample behavior
    single = {k: (v[0] if torch.is_tensor(v) else v[0]) for k, v in batch.items()}
    assert torch.equal(unmirror_sample(single, is_right=True)["verts"], single["verts"])
    assert torch.equal(unmirror_sample(single, is_right=False)["verts"], mirror_points(single["verts"]))


def test_mirror_sample_supports_rotmat_obj_rot_and_numpy():
    R_obj = _random_rotmats((3,), seed=9).numpy()
    bbox = np.array([0.15, -0.2, 0.35], dtype=np.float32)
    sample = {"obj_rot": R_obj, "bbox_info": bbox}

    mir = mirror_sample(sample)
    assert isinstance(mir["obj_rot"], np.ndarray)
    assert isinstance(mir["bbox_info"], np.ndarray)
    assert np.allclose(mir["bbox_info"], mirror_bbox_info(bbox))
    assert np.allclose(mirror_sample(mir)["obj_rot"], R_obj, atol=1e-6)
