"""The 8 hand metrics of Tables 1 and 2.

| Vertices (778) | Joints (21) | Error, in millimeters                          |
|----------------|-------------|------------------------------------------------|
| MPVPE          | MPJPE       | in the camera frame, without alignment         |
| RRV            | RRJ         | after subtracting the wrist                    |
| PAV            | PAJ         | after Procrustes alignment, scale included     |
| AUCV           | AUCJ        | area under the PCK curve of MPVPE/MPJPE (0-1)  |

Inputs follow data.contract: meters, camera frame, DexYCB joint order and fingertips.
Mirroring both prediction and ground truth does not change these metrics, so left hands
can stay in canonical space.

Usage:
    results = [hand_metrics(model(batch), batch) for batch in loader]
    table_row = average_metrics(results)
"""

import torch

from utils.constants import NUM_JOINTS, NUM_VERTICES, WRIST

# Same order as the columns of the tables
HAND_METRICS = ("MPVPE", "RRV", "PAV", "AUCV", "MPJPE", "RRJ", "PAJ", "AUCJ")

AUC_MAX_MM = 50.0


def point_errors(pred, gt):
    """Distance between corresponding points: (B, N, 3), (B, N, 3) -> (B, N)."""
    return (pred - gt).norm(dim=-1)


def procrustes_align(pred, gt):
    """Move pred (B, N, 3) onto gt with the best rotation, translation and uniform scale.

    Reflections are not allowed: a left hand cannot be aligned to a right one.
    """
    pred_mean, gt_mean = pred.mean(dim=1, keepdim=True), gt.mean(dim=1, keepdim=True)
    p, g = pred - pred_mean, gt - gt_mean

    U, S, Vh = torch.linalg.svd(p.transpose(1, 2) @ g)
    sign = torch.ones_like(S)
    sign[:, -1] = torch.linalg.det(U @ Vh).sign()  # -1 where the best fit is a reflection
    R = (U * sign[:, None]) @ Vh  # for row vectors: g ~ scale * p @ R
    # The clamp only matters if all the predicted points coincide
    scale = (S * sign).sum(dim=-1) / p.square().sum(dim=(1, 2)).clamp(min=1e-12)
    return scale[:, None, None] * p @ R + gt_mean


def pck_auc(errors_mm, max_mm=AUC_MAX_MM):
    """Area under the PCK curve between 0 and max_mm, divided by max_mm: (B, N) -> (B,).

    PCK(t) is the fraction of points with error <= t. A point with error e counts for all
    t >= e, so it adds exactly max(0, 1 - e / max_mm): no need to sample the thresholds.
    """
    return (1 - errors_mm / max_mm).clamp(min=0).mean(dim=-1)


@torch.no_grad()
def hand_metrics(pred, gt):
    """Compute the 8 metrics for each frame of a batch.

    Args:
        pred, gt: dictionaries with "verts" (B, 778, 3) and "joints" (B, 21, 3), in meters.

    Returns:
        {metric name: (B,) tensor}, in the order of HAND_METRICS. The values are per frame,
        so that they can also be grouped, e.g. by object.
    """
    for key, num_points in (("verts", NUM_VERTICES), ("joints", NUM_JOINTS)):
        expected = (len(gt[key]), num_points, 3)
        for name, points in (("pred", pred[key]), ("gt", gt[key])):
            assert points.shape == expected, f"{name} {key}: shape {tuple(points.shape)}, expected {expected}"

    metrics = {}
    for key, (absolute, root_relative, aligned, auc) in (
        ("verts", ("MPVPE", "RRV", "PAV", "AUCV")),
        ("joints", ("MPJPE", "RRJ", "PAJ", "AUCJ")),
    ):
        # float64 also prevents autocast from running these operations in half precision
        p, g = pred[key].double() * 1000, gt[key].double() * 1000
        # The wrist is a joint, not a vertex: it is the root of the mesh too
        p_wrist = pred["joints"][:, WRIST, None].double() * 1000
        g_wrist = gt["joints"][:, WRIST, None].double() * 1000

        errors = point_errors(p, g)
        metrics[absolute] = errors.mean(dim=-1)
        metrics[root_relative] = point_errors(p - p_wrist, g - g_wrist).mean(dim=-1)
        metrics[aligned] = point_errors(procrustes_align(p, g), g).mean(dim=-1)
        metrics[auc] = pck_auc(errors)
    return metrics


def average_metrics(results):
    """Average a list of per-frame results over all the frames: one row of the tables.

    Averaging the batch means instead would give too much weight to a smaller last batch.
    """
    return {name: torch.cat([r[name] for r in results]).mean().item() for name in results[0]}
