"""Ground-truth MANO hand mesh, joints, and absolute rotations for DexYCB (Task R1).

DexYCB stores hand poses (`pose_m`, shape 51) in MANO's 45-D PCA space with the non-flat
mean pose (`flat_hand_mean=False`), whereas HaMeR and `data/contract.py` use absolute
MANO rotation matrices `(16, 3, 3)` (`flat_hand_mean=True`).

This module:
- Converts DexYCB `pose_m` into absolute rotation matrices `hand_rot` `(..., 16, 3, 3)`.
- Runs `smplx.MANOLayer` for the true hand side (`MANO_RIGHT.pkl` or `MANO_LEFT.pkl`)
  in the original camera frame (mirroring into canonical right-hand space is handled
  separately by `utils.geometry.mirror_sample`).
- Reorders MANO's 16 native joints + 5 DexYCB fingertip vertices (`TIP_VERTICES`) into
  the 21-joint DexYCB order (`JOINT_NAMES`) and sets `hand_trans = joints[..., WRIST, :]`.

Verification on real DexYCB scenes (run on Colab after downloading `subject01`):
    python -m utils.mano --verify --num-scenes 10
"""

from __future__ import annotations

import argparse
import pickle
from functools import lru_cache
from pathlib import Path
from typing import Any

import numpy as np
import torch

from utils.calibration import load_betas
from utils.constants import (
    DEXYCB_DIR,
    MANO_DIR,
    NUM_JOINTS,
    NUM_MANO_ROTATIONS,
    NUM_VERTICES,
    SUBJECT,
    TIP_VERTICES,
    WRIST,
)
from utils.geometry import axis_angle_to_rotmat, mirror_points

# Native MANO J_regressor outputs 16 joints in kinematic order:
#   0: wrist, 1-3: index, 4-6: middle, 7-9: little, 10-12: ring, 13-15: thumb.
# Appending the 5 fingertip vertices at indices 16-20 (thumb, index, middle, ring, little)
# and indexing with this tuple produces the 21-joint DexYCB order (`JOINT_NAMES`).
MANO_TO_DEXYCB_JOINTS = (
    0,
    13, 14, 15, 16,  # thumb
    1, 2, 3, 17,     # index
    4, 5, 6, 18,     # middle
    10, 11, 12, 19,  # ring
    7, 8, 9, 20,     # little
)


def _mano_path(is_right: bool, mano_dir: Path | str = MANO_DIR) -> Path:
    filename = "MANO_RIGHT.pkl" if is_right else "MANO_LEFT.pkl"
    path = Path(mano_dir) / filename
    if not path.exists():
        raise FileNotFoundError(
            f"{path} not found. Run `python -m utils.prepare_mano --src <dir>` first."
        )
    return path


@lru_cache(maxsize=8)
def load_mano_params(is_right: bool, mano_dir: Path | str = MANO_DIR) -> dict[str, np.ndarray]:
    """Load plain-NumPy PCA basis (`hands_components`), mean pose (`hands_mean`), and faces."""
    path = _mano_path(is_right, mano_dir)
    with open(path, "rb") as f:
        data = pickle.load(f)
    return {
        "hands_components": np.asarray(data["hands_components"], dtype=np.float32).reshape(45, 45),
        "hands_mean": np.asarray(data["hands_mean"], dtype=np.float32).reshape(45),
        "faces": np.asarray(data["f"], dtype=np.int64).reshape(-1, 3),
    }


@lru_cache(maxsize=8)
def load_mano_layer(
    is_right: bool,
    mano_dir: Path | str = MANO_DIR,
    device: str = "cpu",
) -> Any:
    """Load and cache `smplx.MANOLayer` accepting absolute rotation matrices (`flat_hand_mean=True`)."""
    import smplx

    path = _mano_path(is_right, mano_dir)
    layer = smplx.MANOLayer(
        str(path),
        is_rhand=is_right,
        flat_hand_mean=True,
        use_pca=False,
    )
    layer.eval()
    for param in layer.parameters():
        param.requires_grad_(False)
    return layer.to(device)


def get_mano_faces(is_right: bool = True, mano_dir: Path | str = MANO_DIR) -> np.ndarray:
    """Return MANO triangle faces `(1538, 3)` as `int64`."""
    return load_mano_params(is_right, mano_dir)["faces"].copy()


def pca_pose_to_rotmats(
    pose_m: np.ndarray | torch.Tensor,
    is_right: bool,
    mano_dir: Path | str = MANO_DIR,
) -> torch.Tensor:
    """Convert DexYCB PCA `pose_m` `(..., 48 or 51)` to absolute MANO rotation matrices `(..., 16, 3, 3)`.

    DexYCB packs `pose_m` as `[global_orient (3), pca_coeffs (45), transl (3)]` with
    `flat_hand_mean=False`. Adding `hands_mean` and projecting via `hands_components`
    produces absolute axis-angle rotations compatible with `smplx.MANOLayer` and HaMeR.
    """
    pose = torch.as_tensor(pose_m, dtype=torch.float32)
    if pose.shape[-1] not in (48, 51):
        raise ValueError(f"Expected pose_m last dim 48 or 51, got shape {tuple(pose.shape)}")

    params = load_mano_params(is_right, mano_dir)
    components = torch.from_numpy(params["hands_components"]).to(device=pose.device, dtype=pose.dtype)
    hand_mean = torch.from_numpy(params["hands_mean"]).to(device=pose.device, dtype=pose.dtype)

    batch_shape = pose.shape[:-1]
    global_aa = pose[..., :3].unsqueeze(-2)  # (..., 1, 3)
    pca_coeffs = pose[..., 3:48]             # (..., 45)
    hand_aa = (pca_coeffs @ components + hand_mean).reshape(*batch_shape, NUM_MANO_ROTATIONS - 1, 3)

    full_aa = torch.cat((global_aa, hand_aa), dim=-2)  # (..., 16, 3)
    return axis_angle_to_rotmat(full_aa)


def _reorder_mano_joints(joints_16: torch.Tensor, verts: torch.Tensor, is_right: bool) -> torch.Tensor:
    """Combine 16 native MANO joints and 5 DexYCB fingertip vertices into the 21-joint DexYCB order."""
    side = "right" if is_right else "left"
    tips = verts[:, list(TIP_VERTICES[side]), :]
    combined = torch.cat((joints_16[:, :16, :], tips), dim=1)
    return combined[:, list(MANO_TO_DEXYCB_JOINTS), :]


@torch.no_grad()
def mano_forward_dexycb(
    pose_m: np.ndarray | torch.Tensor,
    betas: np.ndarray | torch.Tensor,
    is_right: bool,
    mano_dir: Path | str = MANO_DIR,
    device: str | torch.device = "cpu",
) -> dict[str, torch.Tensor]:
    """Compute ground-truth MANO mesh, DexYCB joints, absolute rotations, and wrist position.

    Args:
        pose_m: DexYCB MANO parameters of shape `(51,)` (single frame) or `(N, 51)` (batch).
            Note: `labels_*.npz["pose_m"]` has shape `(1, 51)`; pass `pose_m[0]` for unbatched
            outputs matching `SAMPLE_SPEC` or pass `(N, 51)` for batched outputs.
        betas: MANO shape parameters `(10,)`, `(1, 10)`, or `(N, 10)`.
        is_right: True for right hand, False for left hand. Always evaluates the true-side
            MANO model in the original camera frame (mirror afterwards via `utils.geometry`).
        mano_dir: directory containing `MANO_RIGHT.pkl` and `MANO_LEFT.pkl`.
        device: target torch device.

    Returns:
        Dictionary in meters in the original camera frame (NOT mirrored):
        - `"verts"`: `(778, 3)` or `(N, 778, 3)` float32
        - `"joints"`: `(21, 3)` or `(N, 21, 3)` float32 (DexYCB order + `TIP_VERTICES`)
        - `"hand_rot"`: `(16, 3, 3)` or `(N, 16, 3, 3)` float32 (absolute rotations, det=+1)
        - `"hand_trans"`: `(3,)` or `(N, 3)` float32 (`== joints[..., WRIST, :]`)
    """
    dev = torch.device(device)
    pose = torch.as_tensor(pose_m, dtype=torch.float32, device=dev)
    unbatched = pose.ndim == 1
    if unbatched:
        pose = pose.unsqueeze(0)
    if pose.ndim != 2 or pose.shape[-1] != 51:
        raise ValueError(f"Expected pose_m shape (51,) or (N, 51), got {tuple(pose.shape)}")

    N = pose.shape[0]
    betas_t = torch.as_tensor(betas, dtype=torch.float32, device=dev)
    if betas_t.ndim == 1:
        betas_t = betas_t.unsqueeze(0).expand(N, -1)
    elif betas_t.ndim == 2 and betas_t.shape[0] == 1 and N > 1:
        betas_t = betas_t.expand(N, -1)
    if betas_t.shape != (N, 10):
        raise ValueError(f"Expected betas shape (10,) or ({N}, 10), got {tuple(betas_t.shape)}")

    hand_rot = pca_pose_to_rotmats(pose, is_right=is_right, mano_dir=mano_dir)  # (N, 16, 3, 3)
    transl = pose[:, 48:51]  # (N, 3)

    layer = load_mano_layer(is_right=is_right, mano_dir=mano_dir, device=str(dev))
    out = layer(
        betas=betas_t.contiguous(),
        global_orient=hand_rot[:, :1].contiguous(),
        hand_pose=hand_rot[:, 1:].contiguous(),
    )

    # Apply translation explicitly rather than relying on MANOLayer.forward's transl kwarg
    verts = out.vertices + transl[:, None, :]
    joints_16 = out.joints[:, :16, :] + transl[:, None, :]
    joints = _reorder_mano_joints(joints_16, verts, is_right=is_right)
    hand_trans = joints[:, WRIST, :]

    result = {
        "verts": verts.float(),
        "joints": joints.float(),
        "hand_rot": hand_rot.float(),
        "hand_trans": hand_trans.float(),
    }
    if unbatched:
        return {k: v.squeeze(0) for k, v in result.items()}
    return result


@torch.no_grad()
def check_vertex_correspondence(
    mano_dir: Path | str = MANO_DIR,
    device: str | torch.device = "cpu",
) -> dict[str, float]:
    """Check vertex-by-vertex correspondence between mirrored `MANO_LEFT` and `MANO_RIGHT`.

    Evaluates both models in zero pose (identity rotations) and zero shape (`betas = 0`),
    mirrors left-hand vertices with `S = diag(-1, 1, 1)`, and reports Euclidean differences
    in millimeters plus the fraction of vertices whose nearest neighbor has the exact same index.
    """
    dev = torch.device(device)
    eye = torch.eye(3, dtype=torch.float32, device=dev)
    global_orient = eye.view(1, 1, 3, 3)
    hand_pose = eye.view(1, 1, 3, 3).expand(1, NUM_MANO_ROTATIONS - 1, 3, 3).contiguous()
    betas = torch.zeros(1, 10, dtype=torch.float32, device=dev)

    right_layer = load_mano_layer(is_right=True, mano_dir=mano_dir, device=str(dev))
    left_layer = load_mano_layer(is_right=False, mano_dir=mano_dir, device=str(dev))

    verts_r = right_layer(betas=betas, global_orient=global_orient, hand_pose=hand_pose).vertices[0]
    verts_l = left_layer(betas=betas, global_orient=global_orient, hand_pose=hand_pose).vertices[0]
    verts_l_mirrored = mirror_points(verts_l)

    diffs_mm = (verts_r - verts_l_mirrored).norm(dim=-1) * 1000.0
    dists = torch.cdist(verts_r, verts_l_mirrored)
    nearest = dists.argmin(dim=-1)
    exact_match = (nearest == torch.arange(NUM_VERTICES, device=dev)).float().mean().item()

    return {
        "mean_diff_mm": diffs_mm.mean().item(),
        "max_diff_mm": diffs_mm.max().item(),
        "exact_index_match_ratio": exact_match,
    }


def verify_on_dexycb(
    subject_dir: Path = DEXYCB_DIR / SUBJECT,
    mano_dir: Path = MANO_DIR,
    num_scenes: int = 10,
    frames_per_scene: int = 5,
    max_err_mm: float = 1.0,
) -> dict[str, dict[str, float]]:
    """Verify `mano_forward_dexycb` against ground-truth `joint_3d` on real DexYCB scenes."""
    import yaml

    from data.contract import check_batch
    from utils.geometry import mirror_sample, rotmat_to_quat

    corr = check_vertex_correspondence(mano_dir=mano_dir)
    print(
        f"[Vertex correspondence] mean={corr['mean_diff_mm']:.4f} mm | "
        f"max={corr['max_diff_mm']:.4f} mm | "
        f"exact_index_match={corr['exact_index_match_ratio'] * 100:.2f}%"
    )

    scenes = sorted(p for p in subject_dir.iterdir() if (p / "meta.yml").exists())
    if not scenes:
        raise FileNotFoundError(f"No DexYCB scenes found in {subject_dir}")

    # Select balanced right and left scenes
    right_scenes, left_scenes = [], []
    half = max(1, num_scenes // 2)
    for scene in scenes:
        meta = yaml.safe_load((scene / "meta.yml").read_text())
        if meta["mano_sides"][0] == "right":
            if len(right_scenes) < half:
                right_scenes.append((scene, meta))
        else:
            if len(left_scenes) < half:
                left_scenes.append((scene, meta))
        if len(right_scenes) >= half and len(left_scenes) >= half:
            break

    stats: dict[str, list[float]] = {"right": [], "left": []}
    contract_by_side: dict[str, list[dict[str, Any]]] = {"right": [], "left": []}

    for scene, meta in right_scenes + left_scenes:
        is_right = meta["mano_sides"][0] == "right"
        side = "right" if is_right else "left"
        betas = load_betas(meta["mano_calib"][0])
        serial = meta["serials"][0]
        cam_dir = scene / serial

        num_frames = meta["num_frames"]
        indices = np.linspace(0, num_frames - 1, min(frames_per_scene, num_frames), dtype=int)

        for frame in indices:
            with np.load(cam_dir / f"labels_{frame:06d}.npz") as label:
                j3d = label["joint_3d"][0]
                pose_m = label["pose_m"][0]
                pose_y = label["pose_y"][meta["ycb_grasp_ind"]]
            if (j3d == -1).all() or np.allclose(pose_m, 0):
                continue

            out = mano_forward_dexycb(pose_m, betas, is_right=is_right, mano_dir=mano_dir)
            err_mm = out["joints"].numpy() - j3d
            per_joint_mm = np.linalg.norm(err_mm, axis=-1) * 1000.0
            stats[side].append(float(per_joint_mm.max()))

            if len(contract_by_side[side]) < 2:
                sample = {
                    "image": torch.zeros(3, 256, 256, dtype=torch.float32),
                    "K": torch.tensor([[615.0, 0.0, 320.0], [0.0, 615.0, 240.0], [0.0, 0.0, 1.0]]),
                    "bbox_info": torch.tensor([0.1, -0.05, 0.3], dtype=torch.float32),
                    "is_right": torch.tensor(is_right, dtype=torch.bool),
                    "obj_id": torch.tensor(0, dtype=torch.int64),
                    "obj_rot": rotmat_to_quat(pose_y[:3, :3]).float(),
                    "obj_trans": torch.as_tensor(pose_y[:3, 3], dtype=torch.float32),
                    "contact": torch.ones(NUM_VERTICES, dtype=torch.float32),
                    "frame_id": f"{scene.name}/{serial}/{frame:06d}",
                    **out,
                }
                if not is_right:
                    sample = mirror_sample(sample)
                contract_by_side[side].append(sample)

    summary: dict[str, dict[str, float]] = {}
    for side in ("right", "left"):
        errs = stats[side]
        if not errs:
            raise RuntimeError(f"No valid {side}-hand frames evaluated.")
        mean_max = float(np.mean(errs))
        worst = float(np.max(errs))
        summary[side] = {"frames": float(len(errs)), "mean_max_mm": mean_max, "worst_mm": worst}
        print(f"[{side:5s} hand] {len(errs)} frames | mean_max_err={mean_max:.4f} mm | worst={worst:.4f} mm")
        assert worst < max_err_mm, f"{side} hand joint error {worst:.4f} mm >= {max_err_mm} mm"

    contract_samples = contract_by_side["right"] + contract_by_side["left"]
    if contract_samples:
        batch = {
            k: (torch.stack([s[k] for s in contract_samples]) if torch.is_tensor(contract_samples[0][k]) else [s[k] for s in contract_samples])
            for k in contract_samples[0]
        }
        check_batch(batch)
        print(
            f"[Contract check] check_batch PASSED on {len(contract_samples)} real samples "
            f"({len(contract_by_side['right'])} right + {len(contract_by_side['left'])} mirrored left)"
        )

    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify DexYCB MANO ground-truth reconstruction (Task R1).")
    parser.add_argument("--verify", action="store_true", help="Run verification on real DexYCB subject01 scenes")
    parser.add_argument("--num-scenes", type=int, default=10, help="Total right+left scenes to sample")
    parser.add_argument("--frames-per-scene", type=int, default=5, help="Frames to sample per scene")
    args = parser.parse_args()

    if args.verify:
        verify_on_dexycb(num_scenes=args.num_scenes, frames_per_scene=args.frames_per_scene)
    else:
        corr = check_vertex_correspondence()
        print("Vertex correspondence (zero pose/betas):", corr)
