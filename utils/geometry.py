"""Geometry utilities for HOI pose estimation.

Parts implemented here:
- R1: Axis-angle, rotation matrix, and unit quaternion (w, x, y, z) conversions;
  canonical right-hand mirroring with S = diag(-1, 1, 1) and selective unmirroring
  matching `data/contract.py`.
- R2: YCB object mesh loading (`merge_vertices`), fast cached point-to-surface
  distances via `trimesh.proximity.ProximityQuery`, active object selection (<= 5 mm),
  per-instant contact precomputation from `pose.npz` with automatic per-scene resume,
  and multi-camera invariance verification.

Part R4 (ADD and PD metrics) will be added to this module without changing R1/R2 APIs.

CLI usage (from the repository root):
    python -m utils.geometry check-meshes
    python -m utils.geometry verify-contacts
    python -m utils.geometry contacts --out-dir /content/drive/MyDrive/HOI_AML/contacts
"""

from __future__ import annotations

import argparse
import os
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from utils.constants import (
    CONTACT_THRESHOLD,
    DATASET_DIR,
    DEXYCB_DIR,
    MANO_DIR,
    NUM_VERTICES,
    OBJECT_MODELS_DIR,
    SUBJECT,
    YCB_CLASSES,
    YCB_ID_TO_OBJ_ID,
)

# Reverse map: contiguous obj_id in [0, 20) -> DexYCB YCB class id
OBJ_ID_TO_YCB_ID = {obj_id: ycb_id for ycb_id, obj_id in YCB_ID_TO_OBJ_ID.items()}

# Diagonal of the reflection matrix S = diag(-1, 1, 1) used to map left hands into
# canonical right-hand space (and back, since S^2 = I).
MIRROR_DIAG = (-1.0, 1.0, 1.0)

# Matrix sign pattern of S @ R @ S for a 3x3 rotation matrix R.
_MIRROR_ROTMAT_SIGNS = (
    (1.0, -1.0, -1.0),
    (-1.0, 1.0, 1.0),
    (-1.0, 1.0, 1.0),
)

# Sign pattern of mirroring a (w, x, y, z) quaternion equivalently to S @ R @ S.
_MIRROR_QUAT_SIGNS = (1.0, 1.0, -1.0, -1.0)

# Contract keys affected by horizontal mirroring.
MIRROR_KEYS = (
    "image",
    "bbox_info",
    "verts",
    "joints",
    "hand_rot",
    "hand_trans",
    "obj_rot",
    "obj_trans",
)


def _to_float_tensor(x: np.ndarray | torch.Tensor) -> tuple[torch.Tensor, bool]:
    """Convert array/tensor to floating torch.Tensor and remember if input was NumPy."""
    is_numpy = isinstance(x, np.ndarray)
    tensor = torch.as_tensor(x)
    if not tensor.is_floating_point():
        tensor = tensor.float()
    return tensor, is_numpy


def _restore_type(tensor: torch.Tensor, is_numpy: bool) -> np.ndarray | torch.Tensor:
    return tensor.detach().cpu().numpy() if is_numpy else tensor


# ---------------------------------------------------------------------------
# Rotation & quaternion conversions
# ---------------------------------------------------------------------------


def axis_angle_to_rotmat(axis_angle: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert axis-angle rotation vectors (..., 3) to rotation matrices (..., 3, 3).

    Uses Rodrigues' formula with a Taylor expansion near theta = 0 so zero vectors
    produce exact identity matrices without NaNs.
    """
    aa, _ = _to_float_tensor(axis_angle)
    if aa.shape[-1] != 3:
        raise ValueError(f"Expected axis_angle last dim 3, got shape {tuple(aa.shape)}")

    batch_shape = aa.shape[:-1]
    wx, wy, wz = aa.unbind(dim=-1)
    zeros = torch.zeros_like(wx)

    # Skew-symmetric cross-product matrix [w]_x
    K = torch.stack(
        (
            torch.stack((zeros, -wz, wy), dim=-1),
            torch.stack((wz, zeros, -wx), dim=-1),
            torch.stack((-wy, wx, zeros), dim=-1),
        ),
        dim=-2,
    )

    theta_sq = (aa * aa).sum(dim=-1, keepdim=True).unsqueeze(-1)  # (..., 1, 1)
    small = theta_sq < 1e-8
    theta = torch.sqrt(theta_sq.clamp(min=1e-16))

    # sin(theta) / theta  and  (1 - cos(theta)) / theta^2
    c1 = torch.where(
        small,
        1.0 - theta_sq / 6.0 + (theta_sq * theta_sq) / 120.0,
        torch.sin(theta) / theta,
    )
    c2 = torch.where(
        small,
        0.5 - theta_sq / 24.0 + (theta_sq * theta_sq) / 720.0,
        (1.0 - torch.cos(theta)) / theta_sq.clamp(min=1e-16),
    )

    eye = torch.eye(3, dtype=aa.dtype, device=aa.device).expand(*batch_shape, 3, 3)
    return eye + c1 * K + c2 * (K @ K)


def rotmat_to_quat(rotmat: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert rotation matrices (..., 3, 3) to unit quaternions (..., 4) in (w, x, y, z).

    Uses Shepperd's method for numerical stability across all rotation angles including pi.
    """
    R, _ = _to_float_tensor(rotmat)
    if R.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotmat shape (..., 3, 3), got {tuple(R.shape)}")

    r00, r01, r02 = R[..., 0, 0], R[..., 0, 1], R[..., 0, 2]
    r10, r11, r12 = R[..., 1, 0], R[..., 1, 1], R[..., 1, 2]
    r20, r21, r22 = R[..., 2, 0], R[..., 2, 1], R[..., 2, 2]

    # Four squared-magnitude indicators (each equals 4 * q_k^2)
    d0 = 1.0 + r00 + r11 + r22
    d1 = 1.0 + r00 - r11 - r22
    d2 = 1.0 - r00 + r11 - r22
    d3 = 1.0 - r00 - r11 + r22

    eps = 1e-12
    s0 = torch.sqrt(d0.clamp(min=eps))
    s1 = torch.sqrt(d1.clamp(min=eps))
    s2 = torch.sqrt(d2.clamp(min=eps))
    s3 = torch.sqrt(d3.clamp(min=eps))

    q0 = 0.5 * torch.stack((s0, (r21 - r12) / s0, (r02 - r20) / s0, (r10 - r01) / s0), dim=-1)
    q1 = 0.5 * torch.stack(((r21 - r12) / s1, s1, (r01 + r10) / s1, (r02 + r20) / s1), dim=-1)
    q2 = 0.5 * torch.stack(((r02 - r20) / s2, (r01 + r10) / s2, s2, (r12 + r21) / s2), dim=-1)
    q3 = 0.5 * torch.stack(((r10 - r01) / s3, (r02 + r20) / s3, (r12 + r21) / s3, s3), dim=-1)

    candidates = torch.stack((q0, q1, q2, q3), dim=-2)  # (..., 4, 4)
    best = torch.stack((d0, d1, d2, d3), dim=-1).argmax(dim=-1)  # (...,)
    gather_idx = best[..., None, None].expand(*R.shape[:-2], 1, 4)
    quat = candidates.gather(dim=-2, index=gather_idx).squeeze(-2)

    quat = quat / quat.norm(dim=-1, keepdim=True).clamp(min=eps)
    # Canonicalize hemisphere so w >= 0 when w is non-zero
    sign = torch.where(quat[..., :1] < 0, -torch.ones_like(quat[..., :1]), torch.ones_like(quat[..., :1]))
    return quat * sign


def quat_to_rotmat(quat: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert quaternions (..., 4) in (w, x, y, z) to rotation matrices (..., 3, 3)."""
    q, _ = _to_float_tensor(quat)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quat last dim 4, got shape {tuple(q.shape)}")

    q = q / q.norm(dim=-1, keepdim=True).clamp(min=1e-12)
    w, x, y, z = q.unbind(dim=-1)

    xx, yy, zz = x * x, y * y, z * z
    xy, xz, yz = x * y, x * z, y * z
    wx, wy, wz = w * x, w * y, w * z

    row0 = torch.stack((1.0 - 2.0 * (yy + zz), 2.0 * (xy - wz), 2.0 * (xz + wy)), dim=-1)
    row1 = torch.stack((2.0 * (xy + wz), 1.0 - 2.0 * (xx + zz), 2.0 * (yz - wx)), dim=-1)
    row2 = torch.stack((2.0 * (xz - wy), 2.0 * (yz + wx), 1.0 - 2.0 * (xx + yy)), dim=-1)
    return torch.stack((row0, row1, row2), dim=-2)


def xyzw_to_wxyz(quat_xyzw: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert DexYCB pose.npz quaternion (x, y, z, w) -> contract quaternion (w, x, y, z)."""
    q, _ = _to_float_tensor(quat_xyzw)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quat last dim 4, got shape {tuple(q.shape)}")
    return torch.stack((q[..., 3], q[..., 0], q[..., 1], q[..., 2]), dim=-1)


def wxyz_to_xyzw(quat_wxyz: np.ndarray | torch.Tensor) -> torch.Tensor:
    """Convert contract quaternion (w, x, y, z) -> (x, y, z, w)."""
    q, _ = _to_float_tensor(quat_wxyz)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected quat last dim 4, got shape {tuple(q.shape)}")
    return torch.stack((q[..., 1], q[..., 2], q[..., 3], q[..., 0]), dim=-1)


# ---------------------------------------------------------------------------
# Canonical right-hand mirroring (S = diag(-1, 1, 1))
# ---------------------------------------------------------------------------


def mirror_image(image: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Horizontally flip an image or batch of images.

    Conventions:
    - `torch.Tensor`: channels-first `(C, H, W)` or `(B, C, H, W)` -> flip last dim (width).
    - `np.ndarray`: channels-last `(H, W, C)`, `(H, W)`, or `(B, H, W, C)` -> flip width axis.
    """
    if isinstance(image, torch.Tensor):
        if image.ndim < 2:
            raise ValueError(f"Expected image tensor with ndim >= 2, got {tuple(image.shape)}")
        return image.flip(-1).contiguous()
    if isinstance(image, np.ndarray):
        if image.ndim == 2:
            return np.ascontiguousarray(image[:, ::-1])
        if image.ndim == 3:
            return np.ascontiguousarray(image[:, ::-1, :])
        if image.ndim == 4:
            width_axis = 2 if image.shape[-1] in (1, 3, 4) else 3
            return np.ascontiguousarray(np.flip(image, axis=width_axis))
        raise ValueError(f"Unsupported image ndarray shape: {image.shape}")
    raise TypeError(f"Unsupported image type: {type(image)}")


def mirror_bbox_info(bbox_info: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Mirror `bbox_info` (..., 3) by flipping the sign of its first entry `(cx - ppx) / fx`."""
    t, is_numpy = _to_float_tensor(bbox_info)
    if t.shape[-1] != 3:
        raise ValueError(f"Expected bbox_info last dim 3, got shape {tuple(t.shape)}")
    signs = torch.tensor(MIRROR_DIAG, dtype=t.dtype, device=t.device)
    return _restore_type(t * signs, is_numpy)


def mirror_points(points: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Mirror 3D points or translations (..., 3): `(x, y, z) -> (-x, y, z)`."""
    t, is_numpy = _to_float_tensor(points)
    if t.shape[-1] != 3:
        raise ValueError(f"Expected points last dim 3, got shape {tuple(t.shape)}")
    signs = torch.tensor(MIRROR_DIAG, dtype=t.dtype, device=t.device)
    return _restore_type(t * signs, is_numpy)


def mirror_rotmat(rotmat: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Mirror 3x3 rotation matrices via `R' = S @ R @ S` (preserves orthonormality and det=+1)."""
    t, is_numpy = _to_float_tensor(rotmat)
    if t.shape[-2:] != (3, 3):
        raise ValueError(f"Expected rotmat shape (..., 3, 3), got {tuple(t.shape)}")
    signs = torch.tensor(_MIRROR_ROTMAT_SIGNS, dtype=t.dtype, device=t.device)
    return _restore_type(t * signs, is_numpy)


def mirror_quaternion(quat: np.ndarray | torch.Tensor) -> np.ndarray | torch.Tensor:
    """Mirror (w, x, y, z) quaternions equivalently to `S @ R @ S`: `(w, x, y, z) -> (w, x, -y, -z)`."""
    t, is_numpy = _to_float_tensor(quat)
    if t.shape[-1] != 4:
        raise ValueError(f"Expected quat last dim 4, got shape {tuple(t.shape)}")
    signs = torch.tensor(_MIRROR_QUAT_SIGNS, dtype=t.dtype, device=t.device)
    return _restore_type(t * signs, is_numpy)


def _mirror_value(key: str, value: Any) -> Any:
    if key == "image":
        return mirror_image(value)
    if key == "bbox_info":
        return mirror_bbox_info(value)
    if key in ("verts", "joints", "hand_trans", "obj_trans"):
        return mirror_points(value)
    if key == "hand_rot":
        return mirror_rotmat(value)
    if key == "obj_rot":
        shape = value.shape
        if len(shape) >= 2 and shape[-2:] == (3, 3):
            return mirror_rotmat(value)
        return mirror_quaternion(value)
    return value


def mirror_sample(sample: dict[str, Any]) -> dict[str, Any]:
    """Mirror all present contract keys in `sample` into/out of canonical right-hand space.

    Does not mutate the input dictionary or its tensors. Keys not affected by mirroring
    (such as `K`, `obj_id`, `contact`, `is_right`, `frame_id`) are kept as-is.
    """
    out = dict(sample)
    for key in MIRROR_KEYS:
        if key in sample and sample[key] is not None:
            out[key] = _mirror_value(key, sample[key])
    return out


def unmirror_sample(
    sample: dict[str, Any],
    is_right: bool | np.ndarray | torch.Tensor | None = None,
) -> dict[str, Any]:
    """Mirror predictions or samples back from canonical right-hand space to camera space.

    Args:
        sample: single sample or batched dictionary containing any subset of `MIRROR_KEYS`.
        is_right: optional boolean flag or `(B,)` boolean mask. When omitted, uses
            `sample["is_right"]` if present; otherwise mirrors unconditionally (exact inverse
            of `mirror_sample`). When provided, only elements with `is_right == False` are
            mirrored back while right-hand elements remain unchanged.
    """
    if is_right is None and "is_right" in sample:
        is_right = sample["is_right"]

    if is_right is None:
        return mirror_sample(sample)

    if isinstance(is_right, (bool, np.bool_)):
        return dict(sample) if bool(is_right) else mirror_sample(sample)

    mask_tensor = torch.as_tensor(is_right, dtype=torch.bool)
    if mask_tensor.ndim == 0:
        return dict(sample) if bool(mask_tensor.item()) else mirror_sample(sample)
    if mask_tensor.ndim != 1:
        raise ValueError(f"Expected scalar or 1D `is_right`, got shape {tuple(mask_tensor.shape)}")

    need_flip = ~mask_tensor  # (B,) True where sample was mirrored
    if not need_flip.any():
        return dict(sample)
    if need_flip.all():
        return mirror_sample(sample)

    out = dict(sample)
    for key in MIRROR_KEYS:
        if key not in sample or sample[key] is None:
            continue
        val = sample[key]
        mirrored = _mirror_value(key, val)
        if isinstance(val, torch.Tensor):
            m = need_flip.to(device=val.device).view(-1, *([1] * (val.ndim - 1)))
            out[key] = torch.where(m, mirrored, val)
        elif isinstance(val, np.ndarray):
            m = need_flip.cpu().numpy().reshape(-1, *([1] * (val.ndim - 1)))
            out[key] = np.where(m, mirrored, val)
        else:
            out[key] = mirrored
    return out


# ---------------------------------------------------------------------------
# R2: YCB object meshes, point-to-surface distances, active object & contacts
# ---------------------------------------------------------------------------


@lru_cache(maxsize=64)
def _load_object_mesh_cached(obj_id: int, models_dir_str: str) -> Any:
    import trimesh

    if obj_id not in OBJ_ID_TO_YCB_ID:
        raise KeyError(f"Unknown obj_id {obj_id}; expected in [0, {len(OBJ_ID_TO_YCB_ID)})")
    name = YCB_CLASSES[OBJ_ID_TO_YCB_ID[obj_id]]
    path = Path(models_dir_str) / name / "textured_simple.obj"
    if not path.exists():
        raise FileNotFoundError(
            f"Object mesh not found: {path}. Run `python -m utils.download models` first."
        )
    mesh = trimesh.load(str(path), force="mesh")
    # Merge duplicate vertices along UV/normal seams: 19 of 20 YCB meshes become watertight
    mesh.merge_vertices(merge_tex=True, merge_norm=True)
    return mesh


def load_object_mesh(obj_id: int, models_dir: Path | str = OBJECT_MODELS_DIR) -> Any:
    """Load and cache one YCB mesh (`obj_id` in `[0, 20)`) with merged seam vertices.

    Do not mutate the returned mesh in place; it is shared across cached queries.
    """
    return _load_object_mesh_cached(int(obj_id), str(Path(models_dir)))


@lru_cache(maxsize=64)
def _get_object_proximity_cached(obj_id: int, models_dir_str: str) -> tuple[Any, Any]:
    import trimesh

    mesh = _load_object_mesh_cached(obj_id, models_dir_str)
    return mesh, trimesh.proximity.ProximityQuery(mesh)


def get_object_proximity(
    obj_id: int,
    models_dir: Path | str = OBJECT_MODELS_DIR,
) -> tuple[Any, Any]:
    """Return cached `(mesh, trimesh.proximity.ProximityQuery)` for one YCB object."""
    return _get_object_proximity_cached(int(obj_id), str(Path(models_dir)))


def check_object_meshes(models_dir: Path | str = OBJECT_MODELS_DIR) -> dict[int, bool]:
    """Check `is_watertight` across all 20 YCB object meshes after `merge_vertices`."""
    return {obj_id: bool(load_object_mesh(obj_id, models_dir).is_watertight) for obj_id in sorted(OBJ_ID_TO_YCB_ID)}


def _aabb_distance(points_local: np.ndarray, bounds: np.ndarray) -> float:
    """Exact Euclidean distance between the AABB of `points_local` and mesh `bounds` `(2, 3)`.

    Provides a guaranteed lower bound on the minimum point-to-surface distance so distant
    objects in the scene can be skipped without any approximation error.
    """
    p_min = points_local.min(axis=0)
    p_max = points_local.max(axis=0)
    gap = np.maximum(0.0, np.maximum(bounds[0] - p_max, p_min - bounds[1]))
    return float(np.linalg.norm(gap))


def point_to_surface_distance(points_local: np.ndarray, query: Any) -> np.ndarray:
    """Unsigned Euclidean distance (meters, `float32`) from `points_local` `(N, 3)` to a mesh surface."""
    pts = np.asarray(points_local, dtype=np.float64)
    if pts.ndim != 2 or pts.shape[1] != 3:
        raise ValueError(f"Expected points_local shape (N, 3), got {pts.shape}")
    _, distances, _ = query.on_surface(pts)
    return np.asarray(distances, dtype=np.float32)


def point_to_mesh_distance(
    points_cam: np.ndarray | torch.Tensor,
    obj_rot: np.ndarray | torch.Tensor,
    obj_trans: np.ndarray | torch.Tensor,
    obj_id: int,
    models_dir: Path | str = OBJECT_MODELS_DIR,
) -> np.ndarray:
    """Unsigned point-to-surface distance (meters) from camera-frame points to a posed YCB mesh.

    Transforms query points into the object's local frame (`(p - t) @ R`) so the cached
    object R-tree is reused without transforming or rebuilding the mesh.

    Args:
        points_cam: `(N, 3)` points in camera coordinates (meters).
        obj_rot: `(3, 3)` rotation matrix or `(4,)` unit quaternion in `(w, x, y, z)`.
        obj_trans: `(3,)` object translation in camera coordinates (meters).
        obj_id: contiguous object index in `[0, 20)`.
    """
    pts = np.asarray(points_cam.detach().cpu().numpy() if torch.is_tensor(points_cam) else points_cam, dtype=np.float64)
    t = np.asarray(obj_trans.detach().cpu().numpy() if torch.is_tensor(obj_trans) else obj_trans, dtype=np.float64)

    rot_t = torch.as_tensor(obj_rot, dtype=torch.float64)
    if rot_t.shape == (4,):
        R = quat_to_rotmat(rot_t).detach().cpu().numpy()
    elif rot_t.shape == (3, 3):
        R = rot_t.detach().cpu().numpy()
    else:
        raise ValueError(f"Expected obj_rot shape (3, 3) or (4,), got {tuple(rot_t.shape)}")

    # Row-vector inverse of p_cam = p_local @ R.T + t is p_local = (p_cam - t) @ R
    pts_local = (pts - t) @ R
    _, pq = get_object_proximity(obj_id, models_dir=models_dir)
    return point_to_surface_distance(pts_local, pq)


def parse_pose_npz_objects(
    pose_y: np.ndarray | torch.Tensor,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Parse DexYCB `pose.npz["pose_y"]` `(..., 7)` = `[qx, qy, qz, qw, tx, ty, tz]`.

    Returns:
        `(rotmats, translations, valid)` with shapes `(..., 3, 3)` float32, `(..., 3)` float32,
        and `(...)` bool (`False` for zero or non-finite object poses).
    """
    arr = np.asarray(pose_y.detach().cpu().numpy() if torch.is_tensor(pose_y) else pose_y, dtype=np.float32)
    if arr.shape[-1] != 7:
        raise ValueError(f"Expected pose_y last dim 7 ([qx, qy, qz, qw, tx, ty, tz]), got {arr.shape}")

    q_xyzw = arr[..., :4]
    trans = arr[..., 4:7].copy()
    q_norm = np.linalg.norm(q_xyzw, axis=-1)
    valid = np.isfinite(arr).all(axis=-1) & (q_norm > 0.5)

    q_wxyz = xyzw_to_wxyz(torch.from_numpy(q_xyzw).double())
    rotmats = quat_to_rotmat(q_wxyz).float().numpy()
    return rotmats, trans, valid


def contact_mask_from_distances(
    distances: np.ndarray | torch.Tensor,
    threshold: float = CONTACT_THRESHOLD,
) -> np.ndarray | torch.Tensor:
    """Convert continuous vertex distances (meters) to binary contact labels (`0.0`/`1.0`)."""
    if torch.is_tensor(distances):
        return (torch.isfinite(distances) & (distances <= threshold)).to(torch.float32)
    arr = np.asarray(distances)
    return (np.isfinite(arr) & (arr <= threshold)).astype(np.float32)


def find_active_object(
    hand_verts: np.ndarray | torch.Tensor,
    obj_rotmats: np.ndarray,
    obj_trans: np.ndarray,
    obj_ids: list[int] | np.ndarray,
    valid_mask: np.ndarray | None = None,
    threshold: float = CONTACT_THRESHOLD,
    models_dir: Path | str = OBJECT_MODELS_DIR,
) -> dict[str, Any]:
    """Find the nearest and active (<= `threshold`) object for one frame's hand mesh.

    Uses exact AABB lower-bound sorting so distant table objects are skipped without any
    approximation error.
    """
    verts = np.asarray(
        hand_verts.detach().cpu().numpy() if torch.is_tensor(hand_verts) else hand_verts,
        dtype=np.float64,
    )
    if verts.ndim != 2 or verts.shape[1] != 3:
        raise ValueError(f"Expected hand_verts shape (N, 3), got {verts.shape}")

    candidates: list[tuple[float, int, np.ndarray, Any]] = []
    for idx, obj_id in enumerate(obj_ids):
        oid = int(obj_id)
        if oid < 0 or oid not in OBJ_ID_TO_YCB_ID:
            continue
        if valid_mask is not None and not bool(valid_mask[idx]):
            continue
        R = np.asarray(obj_rotmats[idx], dtype=np.float64)
        t = np.asarray(obj_trans[idx], dtype=np.float64)
        if not (np.isfinite(R).all() and np.isfinite(t).all()):
            continue
        mesh, pq = get_object_proximity(oid, models_dir=models_dir)
        pts_local = (verts - t) @ R
        lb = _aabb_distance(pts_local, mesh.bounds)
        candidates.append((lb, oid, pts_local, pq))

    candidates.sort(key=lambda item: item[0])

    best_min_dist = float("inf")
    best_obj_id = -1
    best_dists = np.full(len(verts), np.inf, dtype=np.float32)

    for lb, oid, pts_local, pq in candidates:
        if lb >= best_min_dist:
            break
        dists = point_to_surface_distance(pts_local, pq)
        d_min = float(dists.min())
        if d_min < best_min_dist:
            best_min_dist = d_min
            best_obj_id = oid
            best_dists = dists

    has_contact = bool(best_obj_id >= 0 and best_min_dist <= threshold)
    active_obj_id = best_obj_id if has_contact else -1
    contact = contact_mask_from_distances(best_dists, threshold=threshold)

    return {
        "distances": best_dists,
        "min_dist": np.float32(best_min_dist),
        "nearest_obj_id": int(best_obj_id),
        "active_obj_id": int(active_obj_id),
        "has_contact": has_contact,
        "contact": contact,
    }


def compute_scene_contacts(
    scene_dir: Path | str,
    mano_dir: Path | str = MANO_DIR,
    models_dir: Path | str = OBJECT_MODELS_DIR,
    threshold: float = CONTACT_THRESHOLD,
) -> dict[str, np.ndarray]:
    """Compute per-instant hand-object distances and active object for one DexYCB scene.

    Reads `<scene>/pose.npz` in the master camera frame (8x fewer queries than per-camera
    labels, geometrically invariant across all 8 synchronized cameras).

    Returns a dictionary ready to save as `<scene>.npz`:
        - `distances`: `(T, 778)` float32, continuous point-to-surface distances in meters
          to the nearest object (`np.inf` if the frame has no valid hand).
        - `min_dist`: `(T,)` float32, minimum hand-object distance per frame (meters).
        - `nearest_obj_id`: `(T,)` int64, nearest object in `[0, 20)` (`-1` if no hand).
        - `active_obj_id`: `(T,)` int64, active object (`<= threshold`), or `-1` if no contact.
        - `has_contact`: `(T,)` bool, True iff `active_obj_id >= 0`.
        - `has_hand`: `(T,)` bool, True iff `pose_m` is valid/non-zero.
        - `grasp_obj_id`: `()` int64, target object from `meta.yml["ycb_grasp_ind"]`.
    """
    import yaml

    from utils.calibration import load_betas
    from utils.mano import mano_forward_dexycb

    scene_path = Path(scene_dir)
    meta = yaml.safe_load((scene_path / "meta.yml").read_text())
    is_right = meta["mano_sides"][0] == "right"
    betas = load_betas(meta["mano_calib"][0])

    ycb_ids = [int(y) for y in meta["ycb_ids"]]
    obj_ids = [YCB_ID_TO_OBJ_ID.get(y, -1) for y in ycb_ids]
    grasp_obj_id = YCB_ID_TO_OBJ_ID[ycb_ids[int(meta["ycb_grasp_ind"])]]

    with np.load(scene_path / "pose.npz") as pose_data:
        pose_m = np.asarray(pose_data["pose_m"], dtype=np.float32)
        pose_y = np.asarray(pose_data["pose_y"], dtype=np.float32)

    if pose_m.ndim == 3:
        pose_m = pose_m[:, 0, :]  # (T, 51)
    T = pose_m.shape[0]

    has_hand = np.isfinite(pose_m).all(axis=-1) & (np.abs(pose_m).sum(axis=-1) > 0.0)
    distances = np.full((T, NUM_VERTICES), np.inf, dtype=np.float32)
    min_dist = np.full(T, np.inf, dtype=np.float32)
    nearest_obj_id = np.full(T, -1, dtype=np.int64)
    active_obj_id = np.full(T, -1, dtype=np.int64)
    has_contact = np.zeros(T, dtype=bool)

    valid_indices = np.flatnonzero(has_hand)
    if len(valid_indices) > 0:
        hand_out = mano_forward_dexycb(
            pose_m[valid_indices],
            betas,
            is_right=is_right,
            mano_dir=mano_dir,
        )
        verts_all = hand_out["verts"].numpy()  # (N_valid, 778, 3)
        obj_R, obj_t, obj_valid = parse_pose_npz_objects(pose_y)

        for local_i, frame_idx in enumerate(valid_indices):
            res = find_active_object(
                verts_all[local_i],
                obj_R[frame_idx],
                obj_t[frame_idx],
                obj_ids,
                valid_mask=obj_valid[frame_idx],
                threshold=threshold,
                models_dir=models_dir,
            )
            distances[frame_idx] = res["distances"]
            min_dist[frame_idx] = res["min_dist"]
            nearest_obj_id[frame_idx] = res["nearest_obj_id"]
            active_obj_id[frame_idx] = res["active_obj_id"]
            has_contact[frame_idx] = res["has_contact"]

    return {
        "distances": distances,
        "min_dist": min_dist,
        "nearest_obj_id": nearest_obj_id,
        "active_obj_id": active_obj_id,
        "has_contact": has_contact,
        "has_hand": has_hand,
        "grasp_obj_id": np.int64(grasp_obj_id),
    }


def load_scene_contacts(
    scene: str,
    contacts_dir: Path | str = DATASET_DIR / "contacts",
) -> dict[str, np.ndarray]:
    """Load precomputed contact arrays for one scene from `<contacts_dir>/<scene>.npz`."""
    path = Path(contacts_dir) / f"{scene}.npz"
    if not path.exists():
        raise FileNotFoundError(f"Contact file not found: {path}")
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def compute_all_contacts(
    subject_dir: Path | str = DEXYCB_DIR / SUBJECT,
    out_dir: Path | str = DATASET_DIR / "contacts",
    mano_dir: Path | str = MANO_DIR,
    models_dir: Path | str = OBJECT_MODELS_DIR,
    threshold: float = CONTACT_THRESHOLD,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Precompute and save `<out_dir>/<scene>.npz` for all scenes in `subject_dir`.

    Automatically skips scenes that already exist on disk unless `overwrite=True` so
    interrupted Colab sessions resume cleanly without losing progress.
    """
    from tqdm import tqdm

    subject_path = Path(subject_dir)
    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    scenes = sorted(p for p in subject_path.iterdir() if (p / "meta.yml").exists())
    if not scenes:
        raise FileNotFoundError(f"No DexYCB scenes found in {subject_path}")

    total_frames = 0
    hand_frames = 0
    contact_frames = 0
    mismatch_frames = 0
    mismatch_scenes: list[tuple[str, int]] = []
    contact_verts_sum = 0
    computed_count = 0
    resumed_count = 0

    for scene_dir in tqdm(scenes, desc="Contacts (R2)"):
        target = out_path / f"{scene_dir.name}.npz"
        if target.exists() and not overwrite:
            res = load_scene_contacts(scene_dir.name, out_path)
            resumed_count += 1
        else:
            res = compute_scene_contacts(
                scene_dir,
                mano_dir=mano_dir,
                models_dir=models_dir,
                threshold=threshold,
            )
            # Atomic write so a mid-write Colab disconnect never leaves a corrupted .npz
            tmp = out_path / f".{scene_dir.name}.tmp.npz"
            np.savez(tmp, **res)
            os.replace(tmp, target)
            computed_count += 1

        T = len(res["has_hand"])
        has_c = res["has_contact"]
        total_frames += T
        hand_frames += int(res["has_hand"].sum())
        n_contact = int(has_c.sum())
        contact_frames += n_contact

        if n_contact > 0:
            grasp_id = int(res["grasp_obj_id"])
            n_mismatch = int((res["active_obj_id"][has_c] != grasp_id).sum())
            mismatch_frames += n_mismatch
            if n_mismatch > 0:
                mismatch_scenes.append((scene_dir.name, n_mismatch))
            mask = contact_mask_from_distances(res["distances"][has_c], threshold=threshold)
            contact_verts_sum += int(mask.sum())

    pct_contact_all = 100.0 * contact_frames / max(total_frames, 1)
    pct_contact_hand = 100.0 * contact_frames / max(hand_frames, 1)
    pct_mismatch = 100.0 * mismatch_frames / max(contact_frames, 1)
    mean_verts = contact_verts_sum / max(contact_frames, 1)

    print(
        f"[R2 summary] {len(scenes)} scenes (computed={computed_count}, resumed={resumed_count}) -> {out_path}\n"
        f"  instants: {total_frames} total | {hand_frames} with hand | "
        f"{contact_frames} with contact <= {threshold * 1000:.1f} mm "
        f"({pct_contact_all:.1f}% of all, {pct_contact_hand:.1f}% of hand frames)\n"
        f"  mean contact vertices per contact frame: {mean_verts:.1f} / {NUM_VERTICES} "
        f"({100.0 * mean_verts / NUM_VERTICES:.1f}%)\n"
        f"  active_obj_id != ycb_grasp_ind: {mismatch_frames}/{contact_frames} contact instants "
        f"({pct_mismatch:.2f}%) across {len(mismatch_scenes)} scenes"
    )
    if mismatch_scenes:
        top = sorted(mismatch_scenes, key=lambda x: x[1], reverse=True)[:5]
        print("  top mismatch scenes:", ", ".join(f"{s} ({n} frames)" for s, n in top))

    return {
        "scenes": len(scenes),
        "computed": computed_count,
        "resumed": resumed_count,
        "total_frames": total_frames,
        "hand_frames": hand_frames,
        "contact_frames": contact_frames,
        "mismatch_frames": mismatch_frames,
        "mismatch_scenes": mismatch_scenes,
        "mean_contact_verts": mean_verts,
    }


def verify_multicamera_contacts(
    scene_dir: Path | str | None = None,
    subject_dir: Path | str = DEXYCB_DIR / SUBJECT,
    mano_dir: Path | str = MANO_DIR,
    models_dir: Path | str = OBJECT_MODELS_DIR,
    num_frames: int = 5,
    max_diff_mm: float = 0.01,
    threshold: float = CONTACT_THRESHOLD,
) -> dict[str, Any]:
    """Verify `pose.npz` distances match per-camera `labels_*.npz` across all 8 cameras."""
    import yaml

    from utils.calibration import load_betas
    from utils.mano import mano_forward_dexycb

    if scene_dir is None:
        scenes = sorted(p for p in Path(subject_dir).iterdir() if (p / "meta.yml").exists())
        if not scenes:
            raise FileNotFoundError(f"No DexYCB scenes found in {subject_dir}")
        scene_path = scenes[0]
    else:
        scene_path = Path(scene_dir)

    meta = yaml.safe_load((scene_path / "meta.yml").read_text())
    is_right = meta["mano_sides"][0] == "right"
    betas = load_betas(meta["mano_calib"][0])
    obj_ids = [YCB_ID_TO_OBJ_ID.get(int(y), -1) for y in meta["ycb_ids"]]

    master = compute_scene_contacts(
        scene_path,
        mano_dir=mano_dir,
        models_dir=models_dir,
        threshold=threshold,
    )
    candidate_frames = np.flatnonzero(master["has_contact"])
    if len(candidate_frames) == 0:
        candidate_frames = np.flatnonzero(master["has_hand"])
    if len(candidate_frames) == 0:
        raise RuntimeError(f"No valid frames in {scene_path}")

    chosen = candidate_frames[np.linspace(0, len(candidate_frames) - 1, min(num_frames, len(candidate_frames)), dtype=int)]

    worst_diff_mm = 0.0
    checked_pairs = 0
    for frame in chosen:
        ref_dists = master["distances"][frame]
        ref_active = int(master["active_obj_id"][frame])
        for serial in meta["serials"]:
            with np.load(scene_path / serial / f"labels_{int(frame):06d}.npz") as label:
                pose_m = label["pose_m"][0]
                pose_y = label["pose_y"]  # (M, 3, 4)
            if np.allclose(pose_m, 0):
                continue
            hand = mano_forward_dexycb(pose_m, betas, is_right=is_right, mano_dir=mano_dir)
            valid_obj = np.isfinite(pose_y).all(axis=(-2, -1)) & (np.abs(pose_y).sum(axis=(-2, -1)) > 0)
            cam_res = find_active_object(
                hand["verts"],
                pose_y[:, :3, :3],
                pose_y[:, :3, 3],
                obj_ids,
                valid_mask=valid_obj,
                threshold=threshold,
                models_dir=models_dir,
            )
            diff_mm = float(np.max(np.abs(cam_res["distances"] - ref_dists)) * 1000.0)
            worst_diff_mm = max(worst_diff_mm, diff_mm)
            assert cam_res["active_obj_id"] == ref_active, (
                f"Active object mismatch at {scene_path.name}/{serial}/{frame:06d}: "
                f"cam={cam_res['active_obj_id']} vs master={ref_active}"
            )
            checked_pairs += 1

    print(
        f"[Multi-camera check] scene={scene_path.name} | {len(chosen)} frames x {len(meta['serials'])} cameras "
        f"({checked_pairs} pairs) | max_diff={worst_diff_mm:.5f} mm (limit < {max_diff_mm} mm)"
    )
    assert worst_diff_mm < max_diff_mm, f"Multi-camera distance diff {worst_diff_mm:.5f} mm >= {max_diff_mm} mm"
    return {"scene": scene_path.name, "checked_pairs": checked_pairs, "max_diff_mm": worst_diff_mm}


def _cli() -> None:
    parser = argparse.ArgumentParser(description="Geometry utilities & R2 contact precomputation.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    sub.add_parser("check-meshes", help="Check watertight status of all 20 YCB meshes after merge_vertices")

    p_verify = sub.add_parser("verify-contacts", help="Verify pose.npz distances against all 8 cameras")
    p_verify.add_argument("--scene", type=str, default=None, help="Scene folder name (default: first scene)")
    p_verify.add_argument("--num-frames", type=int, default=5)

    p_contacts = sub.add_parser("contacts", help="Precompute per-scene contact files for all subject01 scenes")
    p_contacts.add_argument("--out-dir", type=Path, default=DATASET_DIR / "contacts")
    p_contacts.add_argument("--threshold", type=float, default=CONTACT_THRESHOLD)
    p_contacts.add_argument("--overwrite", action="store_true", help="Recompute scenes that already exist in out-dir")

    args = parser.parse_args()
    if args.cmd == "check-meshes":
        status = check_object_meshes()
        closed = sum(status.values())
        open_names = [YCB_CLASSES[OBJ_ID_TO_YCB_ID[i]] for i, ok in status.items() if not ok]
        print(f"[YCB meshes] {closed}/{len(status)} watertight after merge_vertices(merge_tex=True, merge_norm=True)")
        if open_names:
            print(f"  open meshes: {', '.join(open_names)}")
    elif args.cmd == "verify-contacts":
        scene_dir = (DEXYCB_DIR / SUBJECT / args.scene) if args.scene else None
        verify_multicamera_contacts(scene_dir=scene_dir, num_frames=args.num_frames)
    elif args.cmd == "contacts":
        compute_all_contacts(out_dir=args.out_dir, threshold=args.threshold, overwrite=args.overwrite)


if __name__ == "__main__":
    _cli()
