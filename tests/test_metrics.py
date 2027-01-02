import pytest
import torch

from data.contract import fake_batch
from utils.constants import NUM_JOINTS, WRIST
from utils.metrics import HAND_METRICS, average_metrics, hand_metrics, pck_auc, procrustes_align

ERRORS = [name for name in HAND_METRICS if not name.startswith("AUC")]


def make_gt(batch_size=4, seed=0):
    batch = fake_batch(batch_size, seed)
    return {key: batch[key].double() for key in ("verts", "joints")}


def make_noisy(gt, std=0.01, seed=0):
    g = torch.Generator().manual_seed(seed)
    return {key: x + torch.randn(x.shape, generator=g, dtype=x.dtype) * std for key, x in gt.items()}


def check(metrics, expected):
    for name, value in expected.items():
        target = torch.full_like(metrics[name], value)
        assert torch.allclose(metrics[name], target, atol=1e-6), f"{name}: {metrics[name]}, expected {value}"


def test_perfect_prediction():
    gt = make_gt()
    metrics = hand_metrics(gt, gt)
    assert tuple(metrics) == HAND_METRICS
    assert all(value.shape == (4,) for value in metrics.values())
    check(metrics, {**dict.fromkeys(ERRORS, 0), "AUCV": 1, "AUCJ": 1})


def test_translation_only_affects_absolute_metrics():
    gt = make_gt()
    offset = torch.tensor([0.006, 0.008, 0.0])  # 10 mm
    metrics = hand_metrics({key: x + offset for key, x in gt.items()}, gt)
    check(metrics, {"MPVPE": 10, "MPJPE": 10, "AUCV": 0.8, "AUCJ": 0.8, "RRV": 0, "RRJ": 0, "PAV": 0, "PAJ": 0})


def test_wrist_is_the_root_of_joints_and_vertices():
    gt = make_gt()
    pred = {key: x.clone() for key, x in gt.items()}
    pred["joints"][:, WRIST, 2] += 0.021
    # One joint is 21 mm off. Relative to it, the other 20 joints and all the vertices are
    metrics = hand_metrics(pred, gt)
    check(metrics, {"MPJPE": 21 / NUM_JOINTS, "RRJ": 21 * 20 / NUM_JOINTS, "MPVPE": 0, "RRV": 21})


def test_procrustes_removes_rotation_scale_and_translation():
    gt = make_gt()
    R = fake_batch(4, seed=1)["hand_rot"][:, 0].double()
    offset = torch.tensor([0.1, -0.2, 0.3])
    pred = {key: 1.3 * x @ R + offset for key, x in gt.items()}
    assert torch.allclose(procrustes_align(pred["joints"], gt["joints"]), gt["joints"], atol=1e-5)
    metrics = hand_metrics(pred, gt)
    assert (metrics["RRJ"] > 1).all() and (metrics["RRV"] > 1).all()
    assert (metrics["PAJ"] < 0.01).all() and (metrics["PAV"] < 0.01).all()


def test_mirroring():
    gt = make_gt()
    pred = make_noisy(gt)
    S = torch.tensor([-1.0, 1.0, 1.0])
    mirror = lambda hand: {key: x * S for key, x in hand.items()}
    # Mirroring both changes nothing, mirroring only one is an error that Procrustes must not hide
    original, mirrored = hand_metrics(pred, gt), hand_metrics(mirror(pred), mirror(gt))
    for name in HAND_METRICS:
        assert torch.allclose(original[name], mirrored[name])
    assert (hand_metrics(mirror(gt), gt)["PAJ"] > 1).all()


def test_auc():
    errors = torch.tensor([[0.0, 0.0], [25.0, 25.0], [50.0, 80.0], [0.0, 100.0]])
    assert pck_auc(errors).tolist() == [1, 0.5, 0, 0.5]

    # Same value as integrating the PCK curve numerically
    errors = torch.rand(1, 1000, generator=torch.Generator().manual_seed(0), dtype=torch.float64) * 80
    thresholds = torch.linspace(0, 50, 5001, dtype=torch.float64)
    pck = (errors <= thresholds[:, None]).double().mean(dim=-1)
    assert pck_auc(errors).item() == pytest.approx(torch.trapezoid(pck, thresholds).item() / 50, abs=1e-4)


def test_average_is_over_frames_not_batches():
    gt = make_gt(5)
    pred = make_noisy(gt)
    pred["joints"][4] += 0.1  # the last frame, alone in its batch, is much worse
    parts = [hand_metrics({k: x[s] for k, x in pred.items()}, {k: x[s] for k, x in gt.items()})
             for s in (slice(0, 4), slice(4, 5))]
    whole = average_metrics([hand_metrics(pred, gt)])
    assert tuple(whole) == HAND_METRICS
    assert average_metrics(parts) == pytest.approx(whole)


def test_autocast_does_not_change_the_result():
    gt = {key: x.float() for key, x in make_gt().items()}
    pred = make_noisy(gt)
    expected = hand_metrics(pred, gt)
    with torch.autocast("cpu", dtype=torch.bfloat16):
        metrics = hand_metrics(pred, gt)
    for name in HAND_METRICS:
        assert torch.equal(metrics[name], expected[name])


def test_collapsed_prediction_is_finite():
    gt = make_gt()
    metrics = hand_metrics({key: torch.zeros_like(x) for key, x in gt.items()}, gt)
    assert all(value.isfinite().all() for value in metrics.values())


def test_wrong_shape():
    gt = make_gt()
    with pytest.raises(AssertionError, match="pred joints"):
        hand_metrics({"verts": gt["verts"], "joints": gt["joints"][:1]}, gt)
