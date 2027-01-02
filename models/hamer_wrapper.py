"""Wrapper around HaMeR without detector dependencies (ViTPose / detectron2).

Responsibilities:
- Download and load the pretrained HaMeR model using the local MANO files prepared by
  `utils.prepare_mano` (no detector, no renderer, no chumpy at runtime).
- Convert HaMeR's weak-perspective crop camera `(s, tx, ty)` into a full 3D translation
  in the real camera frame using `bbox_info` and `K`.
- Replace HaMeR's fingertip vertices with the DexYCB ones (`TIP_VERTICES["right"]`).
- Return predictions matching `data.contract` (`verts`, `joints`, `hand_rot`, `hand_trans`).
- Extract 1280-D spatially pooled ViT-H features for the HOI model (Part 3) and ContactNet.

Self-test on CPU (without HaMeR installed), from the repository root:
    python -m models.hamer_wrapper
"""

from __future__ import annotations

import importlib
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

from utils.constants import (
    CHECKPOINT_DIR,
    CROP_SIZE,
    MANO_DIR,
    NUM_JOINTS,
    NUM_MANO_ROTATIONS,
    NUM_VERTICES,
    TIP_VERTICES,
    WRIST,
)

# HaMeR ViT-H input width (256x256 crop is centrally sliced to 256x192 via [:, :, :, 32:-32])
HAMER_WIDTH_MARGIN = 32
HAMER_FEATURE_DIM = 1280

# Indices of the five fingertips in JOINT_NAMES (thumb, index, middle, ring, little)
TIP_JOINT_INDICES = (4, 8, 12, 16, 20)

# MANO vertices that HaMeR uses as fingertips (kept here to verify joint ordering on real weights)
HAMER_TIP_VERTICES = (744, 320, 443, 554, 671)

# Pretrained HaMeR archive (same file fetched by HaMeR's fetch_demo_data.sh)
HAMER_ARCHIVE_GDRIVE_ID = "1mv7CUAnm73oKsEEG1xE3xH2C_oqcFSzT"
HAMER_ARCHIVE_URL = "https://www.cs.utexas.edu/~pavlakos/hamer/data/hamer_demo_data.tar.gz"
DEFAULT_HAMER_DIR = CHECKPOINT_DIR / "hamer"


def pred_cam_to_full_cam(
    pred_cam: torch.Tensor,
    bbox_info: torch.Tensor,
    K: torch.Tensor | None = None,
    eps: float = 1e-9,
) -> torch.Tensor:
    """Convert HaMeR weak-perspective crop camera to 3D translation in the real camera frame.

    In HaMeR, `pred_cam = (s, tx, ty)` projects a local 3D point `(X, Y, Z)` into normalized
    crop coordinates `[-1, 1]` as:
        u_norm = s * (X + tx),   v_norm = s * (Y + ty).

    Given a square crop centered at `(cx, cy)` with side `side` in the original image and
    camera intrinsics `K = [[fx, 0, ppx], [0, fy, ppy], [0, 0, 1]]`, `data/contract.py`
    provides:
        bbox_info = ((cx - ppx) / fx, (cy - ppy) / fy, side / fx) = (b0, b1, b2).

    Matching perspective projection `u = ppx + fx * (X + Tx) / Tz` with
    `u = cx + (side / 2) * s * (X + tx)` yields:
        Tz = 2 * fx / (side * s) = 2 / (b2 * s)
        Tx = tx + Tz * b0
        Ty = (fx / fy) * ty + Tz * b1

    Args:
        pred_cam: `(B, 3)` tensor with `(s, tx, ty)`.
        bbox_info: `(B, 3)` tensor with `((cx - ppx) / fx, (cy - ppy) / fy, side / fx)`.
        K: optional `(B, 3, 3)` camera intrinsics; if provided, accounts for `fx / fy`.
        eps: small positive constant to avoid division by zero.

    Returns:
        `(B, 3)` tensor `(Tx, Ty, Tz)` in meters in the real camera frame.
    """
    s = pred_cam[:, 0]
    tx = pred_cam[:, 1]
    ty = pred_cam[:, 2]

    b0 = bbox_info[:, 0]
    b1 = bbox_info[:, 1]
    b2 = bbox_info[:, 2]

    denom = b2 * s
    denom = denom + torch.where(denom >= 0, torch.full_like(denom, eps), torch.full_like(denom, -eps))
    tz = 2.0 / denom
    tx_full = tx + tz * b0

    if K is not None:
        aspect = K[:, 0, 0] / K[:, 1, 1]
        ty_full = aspect * ty + tz * b1
    else:
        ty_full = ty + tz * b1

    return torch.stack((tx_full, ty_full, tz), dim=-1)


def replace_fingertips(
    joints: torch.Tensor,
    verts: torch.Tensor,
    side: str = "right",
) -> torch.Tensor:
    """Replace the 5 fingertip joints with DexYCB's MANO fingertip vertices.

    Does not modify `joints` in place, so it is safe to use inside autograd graphs.

    Args:
        joints: `(B, 21, 3)` 3D joints in DexYCB / OpenPose order.
        verts: `(B, 778, 3)` MANO mesh vertices in the same coordinate frame as `joints`.
        side: `"right"` (canonical space) or `"left"`.

    Returns:
        `(B, 21, 3)` tensor with fingertips taken from `verts[:, TIP_VERTICES[side]]`.
    """
    tip_indices = list(TIP_VERTICES[side])
    out = joints.clone()
    out[:, TIP_JOINT_INDICES, :] = verts[:, tip_indices, :]
    return out


def pack_hand_rotations(global_orient: torch.Tensor, hand_pose: torch.Tensor) -> torch.Tensor:
    """Combine HaMeR's `global_orient` `(B, 1, 3, 3)` and `hand_pose` `(B, 15, 3, 3)` into `(B, 16, 3, 3)`."""
    if global_orient.ndim == 3:
        global_orient = global_orient.unsqueeze(1)
    hand_rot = torch.cat((global_orient, hand_pose), dim=1)
    if hand_rot.shape[1:] != (NUM_MANO_ROTATIONS, 3, 3):
        raise ValueError(f"Expected hand_rot shape (B, {NUM_MANO_ROTATIONS}, 3, 3), got {tuple(hand_rot.shape)}")
    return hand_rot


def pool_backbone_features(conditioning_feats: torch.Tensor) -> torch.Tensor:
    """Spatially average-pool ViT conditioning features `(B, C, H, W)` -> `(B, C)`."""
    if conditioning_feats.ndim == 4:
        return conditioning_feats.mean(dim=(-2, -1))
    if conditioning_feats.ndim == 3:
        return conditioning_feats.mean(dim=1)
    raise ValueError(
        f"Expected 3D or 4D conditioning features, got shape {tuple(conditioning_feats.shape)}"
    )


def download_hamer_checkpoint(target_dir: Path | str = DEFAULT_HAMER_DIR) -> tuple[Path, Path, Path]:
    """Download HaMeR's pretrained checkpoint, config and mean MANO params (skipping ViTPose).

    Returns:
        `(ckpt_path, config_path, mean_params_path)`
    """
    target_dir = Path(target_dir)
    ckpt_path = target_dir / "hamer_ckpts" / "checkpoints" / "hamer.ckpt"
    config_path = target_dir / "hamer_ckpts" / "model_config.yaml"
    mean_params_path = target_dir / "data" / "mano_mean_params.npz"
    done_marker = target_dir / ".hamer_done"

    if done_marker.exists() and ckpt_path.exists() and config_path.exists() and mean_params_path.exists():
        return ckpt_path, config_path, mean_params_path

    target_dir.mkdir(parents=True, exist_ok=True)
    archive = target_dir / "hamer_demo_data.tar.gz"

    if not archive.exists():
        import gdown

        downloaded = gdown.download(id=HAMER_ARCHIVE_GDRIVE_ID, output=str(archive), quiet=False)
        if downloaded is None:
            # Fallback to direct UT Austin mirror if Google Drive quota is hit
            subprocess.run(["curl", "-L", "-o", str(archive), HAMER_ARCHIVE_URL], check=True)

    # Extract only HaMeR checkpoint and MANO mean params, skipping the large vitpose_ckpts folder
    selective = subprocess.run(
        [
            "tar",
            "-xzf",
            str(archive),
            "-C",
            str(target_dir),
            "--strip-components=1",
            "_DATA/hamer_ckpts",
            "_DATA/data",
        ],
        check=False,
    )
    if selective.returncode != 0:
        # Fallback: extract everything and delete vitpose_ckpts afterward
        subprocess.run(
            ["tar", "-xzf", str(archive), "-C", str(target_dir), "--strip-components=1"],
            check=True,
        )
        vitpose_dir = target_dir / "vitpose_ckpts"
        if vitpose_dir.exists():
            shutil.rmtree(vitpose_dir)

    if archive.exists():
        archive.unlink()

    for path in (ckpt_path, config_path, mean_params_path):
        if not path.exists():
            raise FileNotFoundError(f"Expected file missing after HaMeR extraction: {path}")

    done_marker.touch()
    return ckpt_path, config_path, mean_params_path


def _ensure_hamer_importable(hamer_repo_dir: Path | str | None = None) -> None:
    """Ensure the `hamer` repo root is on `sys.path` before importing `hamer.configs`.

    On Colab, cloning `geopavlakos/hamer` into `/content/hamer` can shadow the inner
    `hamer/` package with a namespace package when `/content` is on `sys.path`, or an
    editable install may not refresh the active IPython kernel's path.
    """
    candidates = []
    if hamer_repo_dir is not None:
        candidates.append(Path(hamer_repo_dir))
    candidates.extend([Path("/content/hamer_repo"), Path("/content/hamer")])

    for repo_dir in candidates:
        if (repo_dir / "hamer" / "configs" / "__init__.py").exists():
            repo_str = str(repo_dir.resolve())
            if repo_str not in sys.path:
                sys.path.insert(0, repo_str)
            # Clear any broken namespace package cached before sys.path was updated
            loaded = sys.modules.get("hamer")
            if loaded is not None and getattr(loaded, "__file__", None) is None:
                for mod_name in [k for k in sys.modules if k == "hamer" or k.startswith("hamer.")]:
                    del sys.modules[mod_name]
            importlib.invalidate_caches()
            return


def load_raw_hamer(
    hamer_dir: Path | str = DEFAULT_HAMER_DIR,
    ckpt_path: Path | str | None = None,
    config_path: Path | str | None = None,
    mean_params_path: Path | str | None = None,
    mano_dir: Path | str = MANO_DIR,
    device: torch.device | str | None = None,
    download: bool = True,
    hamer_repo_dir: Path | str | None = None,
) -> tuple[nn.Module, Any]:
    """Instantiate `hamer.models.hamer.HAMER` without detector or renderer and load its weights.

    Requires `geopavlakos/hamer` cloned in `/content/hamer_repo` (or installed without detector deps):
        git clone --depth 1 https://github.com/geopavlakos/hamer.git /content/hamer_repo
        pip install -q timm einops yacs omegaconf hydra-core pytorch-lightning scikit-image pyrootutils
        pip install -q --no-deps --no-build-isolation -e /content/hamer_repo
    """
    _ensure_hamer_importable(hamer_repo_dir=hamer_repo_dir)
    try:
        from hamer.configs import get_config
        from hamer.models.hamer import HAMER
    except ImportError as exc:
        raise ImportError(
            "The `hamer` package is not importable. On Colab, install HaMeR without detector "
            "dependencies via:\n"
            "  git clone --depth 1 https://github.com/geopavlakos/hamer.git /content/hamer_repo\n"
            "  pip install -q timm einops yacs omegaconf hydra-core pytorch-lightning scikit-image pyrootutils\n"
            "  pip install -q --no-deps --no-build-isolation -e /content/hamer_repo"
        ) from exc

    if ckpt_path is None or config_path is None or mean_params_path is None:
        hamer_dir = Path(hamer_dir)
        if download:
            d_ckpt, d_cfg, d_mean = download_hamer_checkpoint(hamer_dir)
        else:
            d_ckpt = hamer_dir / "hamer_ckpts" / "checkpoints" / "hamer.ckpt"
            d_cfg = hamer_dir / "hamer_ckpts" / "model_config.yaml"
            d_mean = hamer_dir / "data" / "mano_mean_params.npz"
        ckpt_path = Path(ckpt_path) if ckpt_path is not None else d_ckpt
        config_path = Path(config_path) if config_path is not None else d_cfg
        mean_params_path = Path(mean_params_path) if mean_params_path is not None else d_mean
    else:
        ckpt_path, config_path, mean_params_path = Path(ckpt_path), Path(config_path), Path(mean_params_path)

    mano_dir = Path(mano_dir)
    if not (mano_dir / "MANO_RIGHT.pkl").exists():
        raise FileNotFoundError(
            f"MANO_RIGHT.pkl not found in {mano_dir}. Run `python -m utils.prepare_mano` first."
        )

    model_cfg = get_config(str(config_path), update_cachedir=False)
    model_cfg.defrost()
    # Avoid loading a separate ViTPose backbone weight file; all weights come from hamer.ckpt
    if hasattr(model_cfg.MODEL, "BACKBONE") and "PRETRAINED_WEIGHTS" in model_cfg.MODEL.BACKBONE:
        del model_cfg.MODEL.BACKBONE["PRETRAINED_WEIGHTS"]
    model_cfg.MANO.DATA_DIR = str(mano_dir)
    model_cfg.MANO.MODEL_PATH = str(mano_dir)
    model_cfg.MANO.MEAN_PARAMS = str(mean_params_path)
    # Disable adversarial discriminator instantiation when not needed
    if hasattr(model_cfg, "LOSS_WEIGHTS") and "ADVERSARIAL" in model_cfg.LOSS_WEIGHTS:
        model_cfg.LOSS_WEIGHTS.ADVERSARIAL = 0.0
    model_cfg.freeze()

    model = HAMER(model_cfg, init_renderer=False)

    # weights_only=False is required on PyTorch >= 2.6 because Lightning checkpoints contain metadata
    checkpoint = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
    state_dict = checkpoint["state_dict"] if isinstance(checkpoint, dict) and "state_dict" in checkpoint else checkpoint
    missing, unexpected = model.load_state_dict(state_dict, strict=False)

    missing_core = [k for k in missing if k.startswith(("backbone.", "mano_head."))]
    if missing_core:
        raise RuntimeError(
            f"Core HaMeR weights were not loaded ({len(missing_core)} missing keys, e.g. {missing_core[:5]})"
        )
    # Unexpected keys from the pretrained discriminator are expected when ADVERSARIAL=0
    unexpected_core = [k for k in unexpected if not k.startswith("discriminator.")]
    if unexpected_core:
        print(f"[HaMeRWrapper] Notice: {len(unexpected_core)} unexpected non-discriminator keys in checkpoint.")

    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)
    return model, model_cfg


class HaMeRWrapper(nn.Module):
    """Project-compliant wrapper around HaMeR (`data/contract.py` input and output format)."""

    def __init__(self, hamer_model: nn.Module, model_cfg: Any = None) -> None:
        super().__init__()
        self.hamer = hamer_model
        self.model_cfg = model_cfg

    @classmethod
    def from_pretrained(
        cls,
        hamer_dir: Path | str = DEFAULT_HAMER_DIR,
        ckpt_path: Path | str | None = None,
        config_path: Path | str | None = None,
        mean_params_path: Path | str | None = None,
        mano_dir: Path | str = MANO_DIR,
        device: torch.device | str | None = None,
        download: bool = True,
        freeze_backbone: bool = False,
        freeze_all: bool = False,
        hamer_repo_dir: Path | str | None = None,
    ) -> "HaMeRWrapper":
        """Load pretrained HaMeR without detector dependencies and wrap it."""
        hamer_model, model_cfg = load_raw_hamer(
            hamer_dir=hamer_dir,
            ckpt_path=ckpt_path,
            config_path=config_path,
            mean_params_path=mean_params_path,
            mano_dir=mano_dir,
            device=device,
            download=download,
            hamer_repo_dir=hamer_repo_dir,
        )
        wrapper = cls(hamer_model, model_cfg=model_cfg)
        if freeze_all:
            wrapper.freeze_all()
        elif freeze_backbone:
            wrapper.freeze_backbone()
        return wrapper

    @classmethod
    def load_finetuned(
        cls,
        finetune_ckpt: Path | str,
        hamer_dir: Path | str = DEFAULT_HAMER_DIR,
        mano_dir: Path | str = MANO_DIR,
        device: torch.device | str | None = None,
        download: bool = True,
        hamer_repo_dir: Path | str | None = None,
    ) -> "HaMeRWrapper":
        """Load a checkpoint saved by `train_hamer.py` (works for both Plan A and Plan B).

        For Plan B checkpoints (`freeze_backbone=True`), only the trainable `mano_head`
        weights were saved to save Google Drive space, so the pretrained HaMeR backbone is
        loaded first and then overlaid with the fine-tuned weights.
        """
        wrapper = cls.from_pretrained(
            hamer_dir=hamer_dir,
            mano_dir=mano_dir,
            device=device,
            download=download,
            hamer_repo_dir=hamer_repo_dir,
        )
        wrapper.load_finetuned_weights(finetune_ckpt)
        return wrapper

    def load_finetuned_weights(self, finetune_ckpt: Path | str) -> dict[str, Any]:
        """Overlay weights from a `train_hamer.py` checkpoint onto an existing wrapper."""
        ckpt = torch.load(str(finetune_ckpt), map_location="cpu", weights_only=False)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        is_partial = bool(ckpt.get("freeze_backbone", False)) if isinstance(ckpt, dict) else False
        missing, unexpected = self.load_state_dict(state_dict, strict=not is_partial)
        if unexpected:
            raise RuntimeError(f"Unexpected keys in fine-tuned checkpoint {finetune_ckpt}: {unexpected[:5]}")
        if is_partial:
            missing_head = [k for k in missing if "mano_head" in k]
            if missing_head:
                raise RuntimeError(f"Missing mano_head keys in Plan B checkpoint: {missing_head[:5]}")
        return ckpt if isinstance(ckpt, dict) else {}

    @staticmethod
    def _slice_vit_input(image: torch.Tensor) -> torch.Tensor:
        """Crop `(B, 3, 256, 256)` to `(B, 3, 256, 192)` as expected by HaMeR's ViT-H backbone."""
        if image.ndim != 4 or image.shape[1:] != (3, CROP_SIZE, CROP_SIZE):
            raise ValueError(
                f"Expected image shape (B, 3, {CROP_SIZE}, {CROP_SIZE}), got {tuple(image.shape)}"
            )
        return image[:, :, :, HAMER_WIDTH_MARGIN:-HAMER_WIDTH_MARGIN]

    def extract_conditioning_feats(self, image: torch.Tensor) -> torch.Tensor:
        """Run only the ViT-H encoder and return the spatial feature map `(B, 1280, 16, 12)`."""
        return self.hamer.backbone(self._slice_vit_input(image))

    def extract_features(self, image: torch.Tensor) -> torch.Tensor:
        """Extract spatially average-pooled `(B, 1280)` encoder features (Task N6 / Part 3 / ContactNet)."""
        feats = self.extract_conditioning_feats(image)
        pooled = pool_backbone_features(feats)
        if pooled.shape[-1] != HAMER_FEATURE_DIM:
            raise RuntimeError(f"Expected {HAMER_FEATURE_DIM}-D features, got {tuple(pooled.shape)}")
        return pooled

    def forward(self, batch: dict[str, Any], return_extra: bool = False) -> dict[str, torch.Tensor]:
        """Run HaMeR on a contract-format batch and convert predictions into the real camera frame.

        Args:
            batch: dictionary containing at least `"image"` `(B, 3, 256, 256)`,
                `"bbox_info"` `(B, 3)`, and optionally `"K"` `(B, 3, 3)`.
            return_extra: if True, also include `betas`, `pred_cam`, `cam_t_full`,
                `verts_local`, `joints_local` (useful for training and diagnostics).

        Returns:
            Dictionary with keys `"verts"`, `"joints"`, `"hand_rot"`, `"hand_trans"`
            following `data/contract.py` (meters, real camera frame, canonical right hand,
            DexYCB fingertips).
        """
        raw_out = self.hamer({"img": batch["image"]})

        pred_cam = raw_out["pred_cam"]  # (B, 3) = (s, tx, ty)
        pred_mano_params = raw_out["pred_mano_params"]
        verts_local = raw_out["pred_vertices"]  # (B, 778, 3)
        joints_local = raw_out["pred_keypoints_3d"]  # (B, 21, 3)

        cam_t_full = pred_cam_to_full_cam(pred_cam, batch["bbox_info"], K=batch.get("K"))
        verts = verts_local + cam_t_full[:, None, :]
        joints = joints_local + cam_t_full[:, None, :]
        joints = replace_fingertips(joints, verts, side="right")

        hand_rot = pack_hand_rotations(
            pred_mano_params["global_orient"],
            pred_mano_params["hand_pose"],
        )
        hand_trans = joints[:, WRIST]

        result: dict[str, torch.Tensor] = {
            "verts": verts,
            "joints": joints,
            "hand_rot": hand_rot,
            "hand_trans": hand_trans,
        }
        if return_extra:
            result.update(
                {
                    "betas": pred_mano_params["betas"],
                    "pred_cam": pred_cam,
                    "cam_t_full": cam_t_full,
                    "verts_local": verts_local,
                    "joints_local": joints_local,
                }
            )
        return result

    def freeze_backbone(self) -> None:
        """Freeze the ViT-H encoder (keeps `mano_head` trainable for Plan B fine-tuning)."""
        for param in self.hamer.backbone.parameters():
            param.requires_grad = False
        self.hamer.backbone.eval()

    def freeze_all(self) -> None:
        """Freeze all HaMeR parameters (for pretrained inference and N6 feature extraction)."""
        for param in self.hamer.parameters():
            param.requires_grad = False
        self.hamer.eval()

    def unfreeze_all(self) -> None:
        """Unfreeze all HaMeR parameters (backbone + decoder; MANO buffers stay non-trainable)."""
        for param in self.hamer.backbone.parameters():
            param.requires_grad = True
        mano_head = getattr(self.hamer, "mano_head", None)
        if mano_head is not None:
            for param in mano_head.parameters():
                param.requires_grad = True

    def enable_gradient_checkpointing(self) -> bool:
        """Enable activation checkpointing on the ViT backbone to fit full fine-tuning on a T4 GPU."""
        backbone = self.hamer.backbone
        enabled = False
        if hasattr(backbone, "use_checkpoint"):
            backbone.use_checkpoint = True
            enabled = True
        blocks = getattr(backbone, "blocks", None)
        if blocks is not None:
            for block in blocks:
                if hasattr(block, "use_checkpoint"):
                    block.use_checkpoint = True
                    enabled = True
        if hasattr(backbone, "set_grad_checkpointing"):
            backbone.set_grad_checkpointing(True)
            enabled = True
        return enabled

    def parameter_summary(self) -> dict[str, dict[str, int]]:
        """Return total and trainable parameter counts for backbone, decoder, and full model."""
        def _counts(module: nn.Module | None) -> dict[str, int]:
            if module is None:
                return {"total": 0, "trainable": 0}
            total = sum(p.numel() for p in module.parameters())
            trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
            return {"total": total, "trainable": trainable}

        return {
            "backbone": _counts(getattr(self.hamer, "backbone", None)),
            "mano_head": _counts(getattr(self.hamer, "mano_head", None)),
            "all": _counts(self.hamer),
        }

    @torch.inference_mode()
    def verify_joint_order(self, batch: dict[str, Any], atol: float = 1e-4) -> float:
        """Verify that raw HaMeR fingertips at `TIP_JOINT_INDICES` match `HAMER_TIP_VERTICES`.

        Run this once on Colab with real pretrained HaMeR weights to confirm that HaMeR's
        21-joint ordering matches `utils.constants.JOINT_NAMES`.

        Returns:
            Maximum absolute difference (in meters) between raw HaMeR fingertip joints
            and `pred_vertices[:, HAMER_TIP_VERTICES]`.
        """
        raw_out = self.hamer({"img": batch["image"]})
        raw_tips = raw_out["pred_keypoints_3d"][:, TIP_JOINT_INDICES, :]
        expected_tips = raw_out["pred_vertices"][:, list(HAMER_TIP_VERTICES), :]
        max_diff = (raw_tips - expected_tips).abs().max().item()
        if max_diff > atol:
            raise AssertionError(
                f"HaMeR joint ordering mismatch: max fingertip diff is {max_diff:.6f} m (atol={atol})"
            )
        return max_diff


@torch.inference_mode()
def extract_dataset_features(
    wrapper: HaMeRWrapper,
    dataloader: Any,
    device: torch.device | str | None = None,
    use_amp: bool = True,
    output_dtype: torch.dtype = torch.float16,
) -> dict[str, Any]:
    """Extract pooled 1280-D encoder features over a DataLoader (Task N6).

    Returns:
        Dictionary with:
        - `"features"`: `(N, 1280)` CPU tensor of `output_dtype`
        - `"frame_id"`: list of `N` frame identifiers matching the features
    """
    if device is None:
        device = next(wrapper.parameters()).device
    device = torch.device(device)

    wrapper.eval()
    all_features: list[torch.Tensor] = []
    all_frame_ids: list[str] = []

    amp_enabled = use_amp and device.type == "cuda"
    for batch in dataloader:
        images = batch["image"].to(device, non_blocking=True)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            feats = wrapper.extract_features(images)
        all_features.append(feats.to(dtype=output_dtype, device="cpu"))
        all_frame_ids.extend(batch["frame_id"])

    features = torch.cat(all_features, dim=0) if all_features else torch.empty((0, HAMER_FEATURE_DIM), dtype=output_dtype)
    return {"features": features, "frame_id": all_frame_ids}


@torch.inference_mode()
def run_hamer_inference(
    wrapper: HaMeRWrapper,
    dataloader: Any,
    device: torch.device | str | None = None,
    use_amp: bool = True,
    compute_errors: bool = True,
) -> dict[str, Any]:
    """Run batched HaMeR inference over a contract-format DataLoader (Task N2 & Table 1).

    Predictions are returned on CPU in float32 following `data/contract.py` conventions
    (meters, real camera frame, canonical right-hand space, DexYCB fingertips).

    If ground-truth `"joints"` / `"verts"` are present in the batches and `compute_errors=True`,
    also returns summary errors in millimeters (`mpjpe_mm`, `rrj_mm`, `mpvpe_mm`, `rrv_mm`,
    `tip_rrj_mm`) in the `"summary"` dictionary.
    """
    if device is None:
        device = next(wrapper.parameters()).device
    device = torch.device(device)

    wrapper.eval()
    amp_enabled = use_amp and device.type == "cuda"

    preds_acc: dict[str, list[torch.Tensor]] = {
        "verts": [],
        "joints": [],
        "hand_rot": [],
        "hand_trans": [],
    }
    frame_ids: list[str] = []

    mpjpe_sum = rrj_sum = mpvpe_sum = rrv_sum = tip_rrj_sum = 0.0
    n_joint_samples = 0
    n_vert_samples = 0

    for batch in dataloader:
        gpu_batch = {
            k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v)
            for k, v in batch.items()
            if k in ("image", "bbox_info", "K")
        }
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            out = wrapper(gpu_batch)

        out_cpu = {k: out[k].detach().float().cpu() for k in preds_acc}
        for k, tensor in out_cpu.items():
            preds_acc[k].append(tensor)
        if "frame_id" in batch:
            frame_ids.extend(batch["frame_id"])

        if compute_errors and "joints" in batch:
            gt_j = batch["joints"].float().cpu()
            pr_j = out_cpu["joints"]
            bsz = gt_j.shape[0]
            mpjpe_sum += (pr_j - gt_j).norm(dim=-1).mean(dim=-1).sum().item()
            pr_j_rr = pr_j - pr_j[:, WRIST : WRIST + 1, :]
            gt_j_rr = gt_j - gt_j[:, WRIST : WRIST + 1, :]
            rrj_per_joint = (pr_j_rr - gt_j_rr).norm(dim=-1)
            rrj_sum += rrj_per_joint.mean(dim=-1).sum().item()
            tip_rrj_sum += rrj_per_joint[:, TIP_JOINT_INDICES].mean(dim=-1).sum().item()
            n_joint_samples += bsz

            if "verts" in batch:
                gt_v = batch["verts"].float().cpu()
                pr_v = out_cpu["verts"]
                mpvpe_sum += (pr_v - gt_v).norm(dim=-1).mean(dim=-1).sum().item()
                pr_v_rr = pr_v - pr_j[:, WRIST : WRIST + 1, :]
                gt_v_rr = gt_v - gt_j[:, WRIST : WRIST + 1, :]
                rrv_sum += (pr_v_rr - gt_v_rr).norm(dim=-1).mean(dim=-1).sum().item()
                n_vert_samples += bsz

    result: dict[str, Any] = {
        k: torch.cat(v, dim=0) for k, v in preds_acc.items()
    }
    if frame_ids:
        result["frame_id"] = frame_ids

    if compute_errors and n_joint_samples > 0:
        summary: dict[str, float] = {
            "num_samples": float(n_joint_samples),
            "mpjpe_mm": (mpjpe_sum / n_joint_samples) * 1000.0,
            "rrj_mm": (rrj_sum / n_joint_samples) * 1000.0,
            "tip_rrj_mm": (tip_rrj_sum / n_joint_samples) * 1000.0,
        }
        if n_vert_samples > 0:
            summary["mpvpe_mm"] = (mpvpe_sum / n_vert_samples) * 1000.0
            summary["rrv_mm"] = (rrv_sum / n_vert_samples) * 1000.0
        result["summary"] = summary

    return result


def _run_self_tests() -> None:
    """Offline unit tests for camera geometry, fingertip replacement, and wrapper contract."""
    from data.contract import fake_batch

    print("Running offline self-tests for models.hamer_wrapper...")

    # 1. Exact perspective projection test for pred_cam_to_full_cam
    fx, fy, ppx, ppy = 615.0, 618.0, 318.0, 242.0
    cx, cy, side = 410.0, 190.0, 220.0
    K = torch.tensor([[[fx, 0.0, ppx], [0.0, fy, ppy], [0.0, 0.0, 1.0]]])
    bbox_info = torch.tensor([[(cx - ppx) / fx, (cy - ppy) / fy, side / fx]])
    s, tx, ty = 7.5, 0.03, -0.02
    pred_cam = torch.tensor([[s, tx, ty]])

    cam_t = pred_cam_to_full_cam(pred_cam, bbox_info, K=K)  # (1, 3)

    # Check projection of a local point (X, Y, 0): must match cx + (side/2) * s * (X + tx)
    X_local, Y_local = 0.05, -0.04
    pt_cam = torch.tensor([X_local, Y_local, 0.0]) + cam_t[0]
    u_proj = fx * (pt_cam[0] / pt_cam[2]) + ppx
    v_proj = fy * (pt_cam[1] / pt_cam[2]) + ppy
    u_expected = cx + 0.5 * side * s * (X_local + tx)
    # Note: for Z=0, fy * Y / Tz = (fy / fx) * (side * s / 2) * Y while offset term matches exact crop center
    v_expected = cy + 0.5 * side * s * ((fy / fx) * Y_local + ty)
    assert torch.allclose(u_proj, torch.tensor(u_expected), atol=1e-4), f"u mismatch: {u_proj} vs {u_expected}"
    assert torch.allclose(v_proj, torch.tensor(v_expected), atol=1e-4), f"v mismatch: {v_proj} vs {v_expected}"

    # Check symmetric square-pixel camera (fx == fy): both center and local offsets match exactly
    K_sq = torch.tensor([[[fx, 0.0, ppx], [0.0, fx, ppy], [0.0, 0.0, 1.0]]])
    bbox_info_sq = torch.tensor([[(cx - ppx) / fx, (cy - ppy) / fx, side / fx]])
    cam_t_sq = pred_cam_to_full_cam(pred_cam, bbox_info_sq, K=K_sq)
    pt_cam_sq = torch.tensor([X_local, Y_local, 0.0]) + cam_t_sq[0]
    v_proj_sq = fx * (pt_cam_sq[1] / pt_cam_sq[2]) + ppy
    v_expected_sq = cy + 0.5 * side * s * (Y_local + ty)
    assert torch.allclose(v_proj_sq, torch.tensor(v_expected_sq), atol=1e-4)

    # Check left-hand mirroring consistency: flipping b0 and tx flips Tx while keeping Ty, Tz unchanged
    bbox_mirrored = bbox_info.clone()
    bbox_mirrored[:, 0] *= -1.0
    pred_cam_mirrored = pred_cam.clone()
    pred_cam_mirrored[:, 1] *= -1.0
    cam_t_mirrored = pred_cam_to_full_cam(pred_cam_mirrored, bbox_mirrored, K=K)
    expected_mirrored = cam_t * torch.tensor([[-1.0, 1.0, 1.0]])
    assert torch.allclose(cam_t_mirrored, expected_mirrored, atol=1e-6)

    # Check realistic DexYCB depth order of magnitude (~0.85 m)
    assert 0.5 < cam_t[0, 2].item() < 1.5, f"Unexpected depth: {cam_t[0, 2].item()}"

    # 2. Fingertip replacement test (and non-in-place safety)
    B = 4
    verts = torch.randn(B, NUM_VERTICES, 3)
    joints = torch.randn(B, NUM_JOINTS, 3)
    joints_before = joints.clone()
    joints_fixed = replace_fingertips(joints, verts, side="right")
    assert torch.equal(joints, joints_before), "replace_fingertips modified input in place"
    assert torch.equal(joints_fixed[:, TIP_JOINT_INDICES, :], verts[:, list(TIP_VERTICES["right"]), :])
    non_tips = [i for i in range(NUM_JOINTS) if i not in TIP_JOINT_INDICES]
    assert torch.equal(joints_fixed[:, non_tips, :], joints[:, non_tips, :])

    # 3. End-to-end HaMeRWrapper test with a lightweight mock model on fake_batch()
    class _DummyBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.proj = nn.Conv2d(3, HAMER_FEATURE_DIM, kernel_size=16, stride=16)
            self.use_checkpoint = False

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.proj(x)

    class _DummyHead(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.fc = nn.Linear(HAMER_FEATURE_DIM, 3)

        def forward(self, feats: torch.Tensor) -> torch.Tensor:
            return self.fc(feats.mean(dim=(-2, -1)))

    class _DummyHaMeR(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.backbone = _DummyBackbone()
            self.mano_head = _DummyHead()

        def forward(self, hamer_batch: dict[str, torch.Tensor]) -> dict[str, Any]:
            x = hamer_batch["img"]
            bsz = x.shape[0]
            feats = self.backbone(x[:, :, :, HAMER_WIDTH_MARGIN:-HAMER_WIDTH_MARGIN])
            _ = self.mano_head(feats)
            eye = torch.eye(3, device=x.device).view(1, 1, 3, 3)
            verts_local = torch.randn(bsz, NUM_VERTICES, 3, device=x.device) * 0.04
            joints_local = torch.randn(bsz, NUM_JOINTS, 3, device=x.device) * 0.04
            # Simulate HaMeR placing its own fingertip vertices at TIP_JOINT_INDICES
            joints_local[:, TIP_JOINT_INDICES, :] = verts_local[:, list(HAMER_TIP_VERTICES), :]
            pred_cam = torch.tensor([[7.0, 0.0, 0.0]], device=x.device).repeat(bsz, 1)
            return {
                "pred_cam": pred_cam,
                "pred_vertices": verts_local,
                "pred_keypoints_3d": joints_local,
                "pred_mano_params": {
                    "global_orient": eye.repeat(bsz, 1, 1, 1),
                    "hand_pose": eye.repeat(bsz, NUM_MANO_ROTATIONS - 1, 1, 1),
                    "betas": torch.zeros(bsz, 10, device=x.device),
                },
            }

    batch = fake_batch(batch_size=B, seed=7)
    wrapper = HaMeRWrapper(_DummyHaMeR())

    # Joint-order verification should pass with zero error on HaMeR-style raw outputs
    assert wrapper.verify_joint_order(batch) == 0.0

    # Forward contract check
    out = wrapper(batch, return_extra=True)
    assert out["verts"].shape == (B, NUM_VERTICES, 3)
    assert out["joints"].shape == (B, NUM_JOINTS, 3)
    assert out["hand_rot"].shape == (B, NUM_MANO_ROTATIONS, 3, 3)
    assert out["hand_trans"].shape == (B, 3)
    assert torch.allclose(out["joints"][:, WRIST], out["hand_trans"])
    assert torch.allclose(
        out["joints"][:, TIP_JOINT_INDICES, :],
        out["verts"][:, list(TIP_VERTICES["right"]), :],
    )

    # Feature extraction check (Task N6)
    feats = wrapper.extract_features(batch["image"])
    assert feats.shape == (B, HAMER_FEATURE_DIM)
    batch2 = fake_batch(batch_size=2, seed=8)
    extracted = extract_dataset_features(wrapper, [batch, batch2], device="cpu", use_amp=False)
    assert extracted["features"].shape == (B + 2, HAMER_FEATURE_DIM)
    assert len(extracted["frame_id"]) == B + 2

    # Batched inference check (Task N2)
    inf = run_hamer_inference(wrapper, [batch, batch2], device="cpu", use_amp=False, compute_errors=True)
    assert inf["verts"].shape == (B + 2, NUM_VERTICES, 3)
    assert inf["joints"].shape == (B + 2, NUM_JOINTS, 3)
    assert inf["hand_rot"].shape == (B + 2, NUM_MANO_ROTATIONS, 3, 3)
    assert inf["hand_trans"].shape == (B + 2, 3)
    assert len(inf["frame_id"]) == B + 2
    assert inf["summary"]["num_samples"] == B + 2
    assert all(torch.isfinite(torch.tensor(v)) for v in inf["summary"].values())

    # Plan B partial checkpoint overlay & load_finetuned signature check
    import tempfile
    from unittest.mock import patch

    with tempfile.TemporaryDirectory() as tmpdir:
        ckpt_file = Path(tmpdir) / "plan_b.pt"
        head_state = {k: v.clone() for k, v in wrapper.state_dict().items() if "mano_head" in k}
        torch.save({"freeze_backbone": True, "model_state_dict": head_state}, ckpt_file)
        wrapper.load_finetuned_weights(ckpt_file)

        captured_kwargs: dict[str, Any] = {}

        def _fake_load_raw_hamer(**kwargs: Any) -> tuple[nn.Module, None]:
            captured_kwargs.update(kwargs)
            return _DummyHaMeR(), None

        with patch.object(sys.modules[__name__], "load_raw_hamer", side_effect=_fake_load_raw_hamer):
            loaded = HaMeRWrapper.load_finetuned(ckpt_file, hamer_repo_dir="/tmp/mock_hamer_repo", download=False)
        assert isinstance(loaded, HaMeRWrapper)
        assert captured_kwargs["hamer_repo_dir"] == "/tmp/mock_hamer_repo"

    # Freezing / checkpointing helpers
    wrapper.freeze_backbone()
    summary = wrapper.parameter_summary()
    assert summary["backbone"]["trainable"] == 0 and summary["mano_head"]["trainable"] > 0
    wrapper.unfreeze_all()
    assert wrapper.parameter_summary()["backbone"]["trainable"] > 0
    assert wrapper.enable_gradient_checkpointing() is True

    print("All models.hamer_wrapper offline self-tests PASSED.")


if __name__ == "__main__":
    _run_self_tests()
