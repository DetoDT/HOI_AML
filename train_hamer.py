"""Fine-tuning script for HaMeR on DexYCB (Tasks N3 & N4).

Implements HaMeR's 3D + 2D + MANO rotation losses without the adversarial discriminator:
- Root-relative 3D joint L1 loss (with DexYCB fingertips)
- Root-relative 3D vertex L1 loss (supervises shape via vertices, not betas)
- 2D keypoint reprojection L1 loss in normalized crop coordinates [-0.5, 0.5]
- Global wrist translation L1 loss (for absolute camera-frame accuracy)
- MANO global_orient and hand_pose rotation matrix MSE losses

Colab T4 safeguards built in:
- Mixed precision (`--amp`), gradient checkpointing (`--grad-checkpoint`), gradient accumulation (`--grad-accum`)
- Plan B option (`--freeze-backbone`) to train only `mano_head` if full fine-tuning is too slow/large
- Subsampling option (`--train-stride 2`) to use every 2nd training frame if epochs are too long
- Per-epoch checkpointing (`last.pt` + `best.pt`) and full `--resume` support for Google Drive

Offline dry-run verification (runs on CPU with fake batches and a mock HaMeR):
    python -m train_hamer --dry-run
"""

from __future__ import annotations

import argparse
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, Subset

from data.contract import fake_batch
from models.hamer_wrapper import (
    DEFAULT_HAMER_DIR,
    HAMER_FEATURE_DIM,
    HAMER_WIDTH_MARGIN,
    HaMeRWrapper,
)
from utils.constants import (
    CHECKPOINT_DIR,
    NUM_JOINTS,
    NUM_MANO_ROTATIONS,
    NUM_VERTICES,
    SEED,
    WANDB_PROJECT,
    WRIST,
)


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def project_joints_to_crop(
    joints_3d: torch.Tensor,
    bbox_info: torch.Tensor,
    K: torch.Tensor | None = None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Project 3D camera-frame joints `(B, J, 3)` into normalized square-crop coordinates `[-0.5, 0.5]`.

    Using `bbox_info = ((cx - ppx) / fx, (cy - ppy) / fy, side / fx)`:
        u_crop = (u - cx) / side = (X / Z - b0) / b2
        v_crop = (v - cy) / side = (fy / fx) * (Y / Z - b1) / b2
    """
    z = joints_3d[..., 2].clamp(min=eps)
    x_norm = joints_3d[..., 0] / z
    y_norm = joints_3d[..., 1] / z

    b0 = bbox_info[:, 0:1]
    b1 = bbox_info[:, 1:2]
    b2 = bbox_info[:, 2:3].clamp(min=eps)

    u_crop = (x_norm - b0) / b2
    if K is not None:
        fy_over_fx = (K[:, 1, 1] / K[:, 0, 0]).unsqueeze(1)
        v_crop = fy_over_fx * (y_norm - b1) / b2
    else:
        v_crop = (y_norm - b1) / b2

    return torch.stack((u_crop, v_crop), dim=-1)


class HaMeRFineTuneLoss(nn.Module):
    """Multi-task 3D + 2D + MANO rotation loss for fine-tuning HaMeR (no adversarial term).

    Reduction convention:
    - The four native HaMeR terms (`kp3d`, `kp2d`, `global_orient`, `hand_pose`) follow
      HaMeR's exact per-sample sum reduction (`sum` over joints/coords/matrix entries,
      averaged over batch size `B`), so HaMeR's default weights `(0.05, 0.01, 0.001, 0.001)`
      preserve the exact relative balance of the original paper while staying batch-size invariant.
    - The two DexYCB-specific terms are scaled compatibly:
      * `trans` uses per-sample `sum / B` over the 3 wrist coordinates (`w_trans=0.2`).
      * `verts` uses element-wise `mean` over `(778, 3)` (`w_verts=1.0`, avoiding a 2334/63
        scale explosion relative to the 21 joints).
    """

    def __init__(
        self,
        w_kp3d: float = 0.05,
        w_kp2d: float = 0.01,
        w_verts: float = 1.0,
        w_trans: float = 0.2,
        w_global_orient: float = 0.001,
        w_hand_pose: float = 0.001,
    ) -> None:
        super().__init__()
        self.w_kp3d = w_kp3d
        self.w_kp2d = w_kp2d
        self.w_verts = w_verts
        self.w_trans = w_trans
        self.w_global_orient = w_global_orient
        self.w_hand_pose = w_hand_pose

    def forward(
        self,
        pred: dict[str, torch.Tensor],
        batch: dict[str, torch.Tensor],
    ) -> tuple[torch.Tensor, dict[str, float]]:
        B = pred["joints"].shape[0]
        pred_wrist = pred["joints"][:, WRIST : WRIST + 1, :]
        gt_wrist = batch["joints"][:, WRIST : WRIST + 1, :]

        # 1. Root-relative 3D keypoints (L1, sum over 21x3, mean over batch — matches HaMeR)
        loss_kp3d = F.l1_loss(pred["joints"] - pred_wrist, batch["joints"] - gt_wrist, reduction="sum") / B

        # 2. Root-relative 3D vertices (L1 mean over 778x3; supervises shape without betas)
        loss_verts = F.l1_loss(pred["verts"] - pred_wrist, batch["verts"] - gt_wrist, reduction="mean")

        # 3. 2D keypoint reprojection in [-0.5, 0.5] (L1, sum over 21x2, mean over batch — matches HaMeR)
        pred_kp2d = project_joints_to_crop(pred["joints"], batch["bbox_info"], K=batch.get("K"))
        gt_kp2d = project_joints_to_crop(batch["joints"], batch["bbox_info"], K=batch.get("K"))
        loss_kp2d = F.l1_loss(pred_kp2d, gt_kp2d, reduction="sum") / B

        # 4. Global wrist translation in camera frame (L1, sum over 3 coords, mean over batch)
        loss_trans = F.l1_loss(pred["hand_trans"], batch["hand_trans"], reduction="sum") / B

        # 5. MANO rotation matrices (MSE, sum over 1x3x3 and 15x3x3, mean over batch — matches HaMeR)
        loss_global_orient = F.mse_loss(pred["hand_rot"][:, 0], batch["hand_rot"][:, 0], reduction="sum") / B
        loss_hand_pose = F.mse_loss(pred["hand_rot"][:, 1:], batch["hand_rot"][:, 1:], reduction="sum") / B

        total = (
            self.w_kp3d * loss_kp3d
            + self.w_verts * loss_verts
            + self.w_kp2d * loss_kp2d
            + self.w_trans * loss_trans
            + self.w_global_orient * loss_global_orient
            + self.w_hand_pose * loss_hand_pose
        )
        terms = {
            "loss": total.item(),
            "kp3d": loss_kp3d.item(),
            "verts": loss_verts.item(),
            "kp2d": loss_kp2d.item(),
            "trans": loss_trans.item(),
            "global_orient": loss_global_orient.item(),
            "hand_pose": loss_hand_pose.item(),
        }
        return total, terms


@torch.inference_mode()
def compute_hand_errors_mm(
    pred: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
) -> dict[str, float]:
    """Compute lightweight hand metrics in millimeters (MPJPE, RRJ, MPVPE, RRV) for validation."""
    pred_j = pred["joints"]
    gt_j = batch["joints"]
    pred_v = pred["verts"]
    gt_v = batch["verts"]

    mpjpe = (pred_j - gt_j).norm(dim=-1).mean().item() * 1000.0
    mpvpe = (pred_v - gt_v).norm(dim=-1).mean().item() * 1000.0

    pred_j_rr = pred_j - pred_j[:, WRIST : WRIST + 1, :]
    gt_j_rr = gt_j - gt_j[:, WRIST : WRIST + 1, :]
    pred_v_rr = pred_v - pred_j[:, WRIST : WRIST + 1, :]
    gt_v_rr = gt_v - gt_j[:, WRIST : WRIST + 1, :]

    rrj = (pred_j_rr - gt_j_rr).norm(dim=-1).mean().item() * 1000.0
    rrv = (pred_v_rr - gt_v_rr).norm(dim=-1).mean().item() * 1000.0
    return {"mpjpe_mm": mpjpe, "rrj_mm": rrj, "mpvpe_mm": mpvpe, "rrv_mm": rrv}


class _FakeContractDataset(Dataset):
    """Deterministic fake dataset built on `data.contract.fake_batch` for `--dry-run` testing."""

    def __init__(self, num_samples: int, seed: int) -> None:
        self._batch = fake_batch(batch_size=num_samples, seed=seed)
        self._len = num_samples

    def __len__(self) -> int:
        return self._len

    def __getitem__(self, idx: int) -> dict[str, Any]:
        return {k: (v[idx] if torch.is_tensor(v) else v[idx]) for k, v in self._batch.items()}


class _MockTrainableHaMeR(nn.Module):
    """Tiny differentiable HaMeR stand-in used only when `--dry-run` runs without HaMeR installed."""

    def __init__(self) -> None:
        super().__init__()
        self.backbone = nn.Sequential(nn.Conv2d(3, HAMER_FEATURE_DIM, kernel_size=16, stride=16))
        self.mano_head = nn.Linear(HAMER_FEATURE_DIM, 3 + NUM_JOINTS * 3 + NUM_VERTICES * 3 + NUM_MANO_ROTATIONS * 9)

    def forward(self, hamer_batch: dict[str, torch.Tensor]) -> dict[str, Any]:
        x = hamer_batch["img"]
        bsz = x.shape[0]
        feats = self.backbone(x[:, :, :, HAMER_WIDTH_MARGIN:-HAMER_WIDTH_MARGIN])
        pooled = feats.mean(dim=(-2, -1))
        raw = self.mano_head(pooled)

        i0 = 3
        i1 = i0 + NUM_JOINTS * 3
        i2 = i1 + NUM_VERTICES * 3

        cam_delta = raw[:, :i0]
        pred_cam = torch.stack(
            (
                F.softplus(cam_delta[:, 0]) + 5.0,
                cam_delta[:, 1] * 0.05,
                cam_delta[:, 2] * 0.05,
            ),
            dim=-1,
        )
        joints_local = raw[:, i0:i1].view(bsz, NUM_JOINTS, 3) * 0.05
        verts_local = raw[:, i1:i2].view(bsz, NUM_VERTICES, 3) * 0.05

        rot_delta = raw[:, i2:].view(bsz, NUM_MANO_ROTATIONS, 3, 3) * 0.05
        eye = torch.eye(3, device=x.device).view(1, 1, 3, 3)
        rot_mats = eye + rot_delta

        return {
            "pred_cam": pred_cam,
            "pred_keypoints_3d": joints_local,
            "pred_vertices": verts_local,
            "pred_mano_params": {
                "global_orient": rot_mats[:, :1],
                "hand_pose": rot_mats[:, 1:],
                "betas": torch.zeros(bsz, 10, device=x.device),
            },
        }


def build_dataloaders(args: argparse.Namespace) -> tuple[DataLoader, DataLoader]:
    """Create train and validation DataLoaders (real DexYCB dataset or fake dataset in dry-run)."""
    if args.dry_run:
        train_ds: Dataset = _FakeContractDataset(num_samples=16, seed=args.seed)
        val_ds: Dataset = _FakeContractDataset(num_samples=8, seed=args.seed + 1)
    else:
        try:
            from data.dexycb import DexYCBDataset  # Owned by Alessio (Task A4)
        except ImportError as exc:
            raise ImportError(
                "Real dataset `data.dexycb.DexYCBDataset` is not available yet (Task A4). "
                "Use `--dry-run` to test `train_hamer.py` on `fake_batch()`."
            ) from exc

        train_ds = DexYCBDataset(split="train", data_dir=args.data_dir)
        val_ds = DexYCBDataset(split="val", data_dir=args.data_dir)

    if args.train_stride > 1:
        indices = list(range(0, len(train_ds), args.train_stride))
        train_ds = Subset(train_ds, indices)

    pin = torch.cuda.is_available() and not args.dry_run
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin,
        drop_last=len(train_ds) >= args.batch_size,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.val_batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin,
    )
    return train_loader, val_loader


def _move_batch(batch: dict[str, Any], device: torch.device) -> dict[str, Any]:
    return {k: (v.to(device, non_blocking=True) if torch.is_tensor(v) else v) for k, v in batch.items()}


def train_one_epoch(
    wrapper: HaMeRWrapper,
    loader: DataLoader,
    criterion: HaMeRFineTuneLoss,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler,
    device: torch.device,
    amp_enabled: bool,
    grad_accum: int,
    max_grad_norm: float,
    freeze_backbone: bool,
) -> dict[str, float]:
    wrapper.train()
    if freeze_backbone:
        # Keep frozen backbone layers (e.g. dropout/norms) in eval mode
        wrapper.hamer.backbone.eval()

    totals: dict[str, float] = {}
    num_steps = 0
    optimizer.zero_grad(set_to_none=True)

    for step, batch in enumerate(loader, start=1):
        batch = _move_batch(batch, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            pred = wrapper(batch)
            loss, terms = criterion(pred, batch)
            scaled_loss = loss / grad_accum

        scaler.scale(scaled_loss).backward()

        is_accum_boundary = (step % grad_accum == 0) or (step == len(loader))
        if is_accum_boundary:
            if max_grad_norm > 0:
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(
                    [p for p in wrapper.parameters() if p.requires_grad],
                    max_grad_norm,
                )
            scaler.step(optimizer)
            scaler.update()
            optimizer.zero_grad(set_to_none=True)

        for k, v in terms.items():
            totals[k] = totals.get(k, 0.0) + v
        num_steps += 1

    return {k: v / max(num_steps, 1) for k, v in totals.items()}


@torch.inference_mode()
def evaluate(
    wrapper: HaMeRWrapper,
    loader: DataLoader,
    criterion: HaMeRFineTuneLoss,
    device: torch.device,
    amp_enabled: bool,
) -> dict[str, float]:
    wrapper.eval()
    totals: dict[str, float] = {}
    num_batches = 0

    for batch in loader:
        batch = _move_batch(batch, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.float16, enabled=amp_enabled):
            pred = wrapper(batch)
            _, terms = criterion(pred, batch)
        errors = compute_hand_errors_mm(pred, batch)
        for k, v in {**terms, **errors}.items():
            totals[k] = totals.get(k, 0.0) + v
        num_batches += 1

    return {k: v / max(num_batches, 1) for k, v in totals.items()}


def save_checkpoint(
    path: Path,
    wrapper: HaMeRWrapper,
    optimizer: torch.optim.Optimizer,
    scheduler: torch.optim.lr_scheduler.LRScheduler,
    scaler: torch.amp.GradScaler,
    epoch: int,
    best_metric: float,
    args: argparse.Namespace,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    # Save only trainable weights if backbone is frozen to save Google Drive space,
    # or the full state_dict when fine-tuning everything.
    if args.freeze_backbone:
        trainable_keys = {name for name, p in wrapper.named_parameters() if p.requires_grad}
        model_state = {k: v.cpu() for k, v in wrapper.state_dict().items() if k in trainable_keys}
    else:
        model_state = {k: v.cpu() for k, v in wrapper.state_dict().items()}

    torch.save(
        {
            "epoch": epoch,
            "best_metric": best_metric,
            "freeze_backbone": args.freeze_backbone,
            "model_state_dict": model_state,
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "args": vars(args),
        },
        path,
    )


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune HaMeR on DexYCB (Tasks N3 & N4).")
    parser.add_argument("--data-dir", type=Path, default=None, help="Prepared DexYCB crop directory")
    parser.add_argument("--hamer-dir", type=Path, default=DEFAULT_HAMER_DIR, help="Pretrained HaMeR checkpoint dir")
    parser.add_argument("--save-dir", type=Path, default=CHECKPOINT_DIR / "hamer_finetune", help="Where to save checkpoints")
    parser.add_argument("--resume", type=Path, default=None, help="Path to last.pt to resume training")

    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--val-batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2, help="Gradient accumulation steps")
    parser.add_argument("--lr", type=float, default=1e-5, help="Learning rate (use ~1e-4 if --freeze-backbone)")
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--train-stride", type=int, default=1, help="Subsample train frames (e.g. 2 = every 2nd frame)")
    parser.add_argument("--num-workers", type=int, default=2)

    parser.add_argument("--freeze-backbone", action="store_true", help="Plan B: freeze ViT-H and train mano_head only")
    parser.add_argument("--grad-checkpoint", action="store_true", help="Plan A: enable ViT gradient checkpointing")
    parser.add_argument("--no-amp", action="store_true", help="Disable mixed precision FP16 on CUDA")

    # Loss weights: exact HaMeR weights (sum-over-sample / B) + DexYCB verts (mean) & trans (sum/B)
    parser.add_argument("--w-kp3d", type=float, default=0.05)
    parser.add_argument("--w-kp2d", type=float, default=0.01)
    parser.add_argument("--w-verts", type=float, default=1.0)
    parser.add_argument("--w-trans", type=float, default=0.2)
    parser.add_argument("--w-global-orient", type=float, default=0.001)
    parser.add_argument("--w-hand-pose", type=float, default=0.001)

    parser.add_argument("--select-metric", choices=("rrj_mm", "mpjpe_mm", "loss"), default="mpjpe_mm")
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--run-name", type=str, default="hamer-finetune")
    parser.add_argument("--no-wandb", action="store_true")
    parser.add_argument("--dry-run", action="store_true", help="Run a fast offline test on fake_batch() with a mock model")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    seed_everything(args.seed)

    if args.dry_run:
        args.epochs = min(args.epochs, 2)
        args.batch_size = min(args.batch_size, 4)
        args.val_batch_size = min(args.val_batch_size, 4)
        args.num_workers = 0
        args.no_wandb = True

    device = torch.device("cuda" if torch.cuda.is_available() and not args.dry_run else "cpu")
    amp_enabled = (device.type == "cuda") and (not args.no_amp)

    if args.dry_run:
        wrapper = HaMeRWrapper(_MockTrainableHaMeR()).to(device)
        if args.freeze_backbone:
            wrapper.freeze_backbone()
    else:
        wrapper = HaMeRWrapper.from_pretrained(
            hamer_dir=args.hamer_dir,
            device=device,
            freeze_backbone=args.freeze_backbone,
        )
        if args.grad_checkpoint and not args.freeze_backbone:
            enabled = wrapper.enable_gradient_checkpointing()
            print(f"[train_hamer] Gradient checkpointing enabled: {enabled}")

    summary = wrapper.parameter_summary()
    print(
        f"[train_hamer] Device={device} | AMP={amp_enabled} | freeze_backbone={args.freeze_backbone} | "
        f"trainable={summary['all']['trainable']/1e6:.2f}M / {summary['all']['total']/1e6:.2f}M"
    )

    train_loader, val_loader = build_dataloaders(args)
    criterion = HaMeRFineTuneLoss(
        w_kp3d=args.w_kp3d,
        w_kp2d=args.w_kp2d,
        w_verts=args.w_verts,
        w_trans=args.w_trans,
        w_global_orient=args.w_global_orient,
        w_hand_pose=args.w_hand_pose,
    )

    trainable_params = [p for p in wrapper.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max(args.epochs, 1), eta_min=args.lr * 0.05)
    scaler = torch.amp.GradScaler("cuda", enabled=amp_enabled)

    start_epoch = 1
    best_metric = float("inf")
    if args.resume is not None:
        ckpt = torch.load(args.resume, map_location="cpu", weights_only=False)
        wrapper.load_state_dict(ckpt["model_state_dict"], strict=not ckpt.get("freeze_backbone", False))
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        scaler.load_state_dict(ckpt["scaler_state_dict"])
        start_epoch = ckpt["epoch"] + 1
        best_metric = ckpt["best_metric"]
        print(f"[train_hamer] Resumed from {args.resume} at epoch {start_epoch} (best={best_metric:.3f})")

    wandb_run = None
    if not args.no_wandb:
        import wandb

        wandb_run = wandb.init(project=WANDB_PROJECT, name=args.run_name, config=vars(args))

    for epoch in range(start_epoch, args.epochs + 1):
        t0 = time.perf_counter()
        train_stats = train_one_epoch(
            wrapper=wrapper,
            loader=train_loader,
            criterion=criterion,
            optimizer=optimizer,
            scaler=scaler,
            device=device,
            amp_enabled=amp_enabled,
            grad_accum=args.grad_accum,
            max_grad_norm=args.max_grad_norm,
            freeze_backbone=args.freeze_backbone,
        )
        val_stats = evaluate(
            wrapper=wrapper,
            loader=val_loader,
            criterion=criterion,
            device=device,
            amp_enabled=amp_enabled,
        )
        scheduler.step()
        elapsed = time.perf_counter() - t0

        current_metric = val_stats[args.select_metric]
        is_best = current_metric < best_metric
        if is_best:
            best_metric = current_metric

        print(
            f"Epoch {epoch:02d}/{args.epochs:02d} ({elapsed:5.1f}s) | "
            f"train_loss={train_stats['loss']:.5f} | val_loss={val_stats['loss']:.5f} | "
            f"MPJPE={val_stats['mpjpe_mm']:.2f} mm | RRJ={val_stats['rrj_mm']:.2f} mm | "
            f"MPVPE={val_stats['mpvpe_mm']:.2f} mm | RRV={val_stats['rrv_mm']:.2f} mm"
            + (" [BEST]" if is_best else "")
        )

        if not args.dry_run:
            save_checkpoint(args.save_dir / "last.pt", wrapper, optimizer, scheduler, scaler, epoch, best_metric, args)
            if is_best:
                save_checkpoint(args.save_dir / "best.pt", wrapper, optimizer, scheduler, scaler, epoch, best_metric, args)

        if wandb_run is not None:
            wandb_run.log(
                {
                    "epoch": epoch,
                    "lr": optimizer.param_groups[0]["lr"],
                    **{f"train/{k}": v for k, v in train_stats.items()},
                    **{f"val/{k}": v for k, v in val_stats.items()},
                }
            )

    if wandb_run is not None:
        wandb_run.finish()


if __name__ == "__main__":
    main()
