"""Unit and real-data tests for geometry utilities: rotations, mirroring (R1) and contacts (R2)."""

import math

import numpy as np
import pytest
import torch

from data.contract import check_batch, fake_batch
from utils.constants import (
    CONTACT_THRESHOLD,
    DEXYCB_DIR,
    MANO_DIR,
    OBJECT_MODELS_DIR,
    SUBJECT,
    YCB_CLASSES,
)
from utils.geometry import (
    MIRROR_KEYS,
    OBJ_ID_TO_YCB_ID,
    _aabb_distance,
    axis_angle_to_rotmat,
    check_object_meshes,
    contact_mask_from_distances,
    mirror_bbox_info,
    mirror_image,
    mirror_points,
    mirror_quaternion,
    mirror_rotmat,
    mirror_sample,
    parse_pose_npz_objects,
    point_to_surface_distance,
    quat_to_rotmat,
    rotmat_to_quat,
    unmirror_sample,
    verify_multicamera_contacts,
    wxyz_to_xyzw,
    xyzw_to_wxyz,
)

_HAS_YCB_MODELS = all((OBJECT_MODELS_DIR / name / "textured_simple.obj").exists() for name in YCB_CLASSES.values())
_HAS_MANO = (MANO_DIR / "MANO_RIGHT.pkl").exists() and (MANO_DIR / "MANO_LEFT.pkl").exists()
_HAS_DEXYCB = (DEXYCB_DIR / SUBJECT).exists() and any((DEXYCB_DIR / SUBJECT).glob("*/meta.yml"))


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


# ---------------------------------------------------------------------------
# R2 tests: AABB lower bound, point-to-surface distances, pose.npz, YCB meshes
# ---------------------------------------------------------------------------


def test_aabb_distance_is_exact_lower_bound():
    bounds = np.array([[-0.5, -0.5, -0.5], [0.5, 0.5, 0.5]], dtype=np.float64)
    # Overlapping AABBs -> lower bound is 0
    assert _aabb_distance(np.array([[0.0, 0.0, 0.0], [1.0, 1.0, 1.0]]), bounds) == 0.0
    # Separated along X by 0.2 m
    assert _aabb_distance(np.array([[0.7, -0.1, 0.2], [0.9, 0.1, 0.4]]), bounds) == pytest.approx(0.2, abs=1e-9)
    # Separated diagonally by (0.3, 0.4, 0.0) -> 0.5 m
    assert _aabb_distance(np.array([[0.8, 0.9, 0.0], [1.0, 1.1, 0.1]]), bounds) == pytest.approx(0.5, abs=1e-9)


def test_point_to_surface_distance_known_box_and_rigid_invariance():
    trimesh = pytest.importorskip("trimesh")

    # Unit box [-0.05, 0.05]^3 (10 cm cube)
    box = trimesh.creation.box(extents=(0.1, 0.1, 0.1))
    pq = trimesh.proximity.ProximityQuery(box)

    pts_local = np.array(
        [
            [0.05, 0.0, 0.0],          # on face -> 0.0 m
            [0.053, 0.0, 0.0],         # 3 mm outside face -> 0.003 m
            [0.08, 0.09, 0.0],         # outside edge by (0.03, 0.04, 0) -> 0.05 m
            [0.048, 0.0, 0.0],         # 2 mm inside face -> unsigned dist 0.002 m
        ],
        dtype=np.float64,
    )
    expected = np.array([0.0, 0.003, 0.05, 0.002], dtype=np.float32)
    dists = point_to_surface_distance(pts_local, pq)
    assert np.allclose(dists, expected, atol=1e-6)

    # Verify rigid transform invariance: forward-transforming points and inverse-transforming back
    R = _random_rotmats((), seed=11).numpy()
    t = np.array([0.12, -0.07, 0.85], dtype=np.float64)
    pts_cam = pts_local @ R.T + t
    pts_back = (pts_cam - t) @ R
    dists_roundtrip = point_to_surface_distance(pts_back, pq)
    assert np.allclose(dists_roundtrip, expected, atol=1e-6)


def test_parse_pose_npz_objects_and_invalid_mask():
    R_true = _random_rotmats((2,), seed=17)
    q_wxyz = rotmat_to_quat(R_true)
    q_xyzw = wxyz_to_xyzw(q_wxyz).float().numpy()
    t_true = np.array([[0.1, -0.2, 0.8], [-0.15, 0.05, 0.9]], dtype=np.float32)

    pose_y = np.zeros((3, 7), dtype=np.float32)
    pose_y[:2, :4] = q_xyzw
    pose_y[:2, 4:7] = t_true
    # Index 2 stays all zeros -> invalid pose

    R_out, t_out, valid = parse_pose_npz_objects(pose_y)
    assert valid.tolist() == [True, True, False]
    assert np.allclose(R_out[:2], R_true.float().numpy(), atol=1e-5)
    assert np.allclose(t_out[:2], t_true, atol=1e-6)
    assert np.isfinite(R_out).all()


def test_contact_mask_from_distances_thresholds():
    dists = np.array([0.0, 0.002, 0.005, 0.007, np.inf], dtype=np.float32)
    assert contact_mask_from_distances(dists, threshold=0.005).tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]
    assert contact_mask_from_distances(dists, threshold=0.002).tolist() == [1.0, 1.0, 0.0, 0.0, 0.0]
    assert contact_mask_from_distances(dists, threshold=0.010).tolist() == [1.0, 1.0, 1.0, 1.0, 0.0]

    dists_t = torch.from_numpy(dists)
    mask_t = contact_mask_from_distances(dists_t, threshold=CONTACT_THRESHOLD)
    assert mask_t.dtype == torch.float32
    assert mask_t.tolist() == [1.0, 1.0, 1.0, 0.0, 0.0]


@pytest.mark.skipif(not _HAS_YCB_MODELS, reason="YCB object meshes not downloaded in dataset/dexycb/models")
def test_ycb_meshes_watertight_after_merge():
    status = check_object_meshes()
    assert len(status) == 20
    open_meshes = [YCB_CLASSES[OBJ_ID_TO_YCB_ID[i]] for i, ok in status.items() if not ok]
    assert open_meshes == ["040_large_marker"], f"Unexpected open YCB meshes: {open_meshes}"


@pytest.mark.skipif(
    not (_HAS_YCB_MODELS and _HAS_MANO and _HAS_DEXYCB),
    reason="Requires YCB meshes, MANO files, and DexYCB subject01",
)
def test_multicamera_contact_invariance():
    res = verify_multicamera_contacts(num_frames=3, max_diff_mm=0.01)
    assert res["checked_pairs"] > 0
    assert res["max_diff_mm"] < 0.01
