import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

from data.contract import check_batch, fake_batch
from data.dexycb import DexYCBDataset, jitter_crop
from utils.constants import CROP_SIZE


def write_prepared(root, split, n, seed):
    """Fake data/prepare.py output: n random crops + labels from fake_batch()."""
    batch = fake_batch(batch_size=n, seed=seed)
    batch["frame_id"] = [f"scene{seed}/cam/{i:06d}" for i in range(n)]
    rng = np.random.default_rng(seed)
    for frame_id in batch["frame_id"]:
        path = root / "crops" / f"{frame_id}.jpg"
        path.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(path), rng.integers(0, 256, (CROP_SIZE, CROP_SIZE, 3), dtype=np.uint8))
    batch["contact"] = batch["contact"].to(torch.uint8)  # stored compact, cast back on read
    torch.save({key: value for key, value in batch.items() if key != "image"}, root / f"{split}.pt")
    return batch


def test_batches_follow_contract(tmp_path):
    torch.manual_seed(0)
    stored = write_prepared(tmp_path, "train", 8, seed=1)
    write_prepared(tmp_path, "val", 8, seed=2)
    train, val = DexYCBDataset("train", tmp_path), DexYCBDataset("val", tmp_path)

    for ds in (train, val):
        check_batch(next(iter(DataLoader(ds, batch_size=4))))

    # val is deterministic and keeps the stored bbox_info; train is augmented
    assert torch.equal(val[0]["image"], val[0]["image"])
    assert torch.equal(val[0]["bbox_info"], torch.load(tmp_path / "val.pt")["bbox_info"][0])
    assert not torch.equal(train[0]["image"], train[0]["image"])
    assert not torch.equal(train[0]["bbox_info"], stored["bbox_info"][0])
    assert torch.equal(train[0]["verts"], stored["verts"][0])  # 3D labels untouched


def project(point, bbox_info, K):
    """Pixel of a camera-frame 3D point in the crop described by bbox_info."""
    b0, b1, b2 = bbox_info.tolist()
    x, y = point[0] / point[2], point[1] / point[2]
    fy_over_fx = float(K[1, 1] / K[0, 0])
    return np.array([((x - b0) / b2 + 0.5) * CROP_SIZE, (fy_over_fx * (y - b1) / b2 + 0.5) * CROP_SIZE])


def test_jitter_keeps_bbox_info_exact():
    K = torch.tensor([[615.0, 0, 320], [0, 610, 240], [0, 0, 1]])
    bbox_info = torch.tensor([0.04, -0.02, 0.25])
    point = np.array([0.05, -0.03, 0.8])

    # Gaussian dot where the 3D point projects in the stored crop
    u, v = project(point, bbox_info, K)
    yy, xx = np.mgrid[:CROP_SIZE, :CROP_SIZE]
    dot = np.exp(-((xx - u) ** 2 + (yy - v) ** 2) / 8).astype(np.float32)
    image = np.repeat(dot[..., None], 3, axis=2)

    new_image, new_bbox = jitter_crop(image, bbox_info, K, shift=(0.04, -0.03), scale=0.95)
    weights = new_image[..., 0]
    centroid = np.array([(weights * xx).sum(), (weights * yy).sum()]) / weights.sum()
    assert np.abs(centroid - project(point, new_bbox, K)).max() < 0.1
