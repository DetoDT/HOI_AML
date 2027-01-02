"""Geometry utilities for HOI pose estimation.

Part R1 (implemented here):
- Axis-angle, rotation matrix, and unit quaternion (w, x, y, z) conversions.
- Canonical right-hand mirroring with S = diag(-1, 1, 1) and selective unmirroring
  matching `data/contract.py`.

Parts R2 (hand-object contact distances / active object) and R4 (ADD / PD metrics)
will be added to this module without changing the R1 API.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import torch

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
