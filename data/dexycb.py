"""PyTorch dataset of the prepared DexYCB crops (A4).

Reads what data/prepare.py (A3) writes in data_dir:
    crops/<scene>/<serial>/<frame>.jpg   256x256 RGB crops, left hands already mirrored
    <split>.pt                           {"frame_id": [str], key: tensor (N, ...)} for every
                                         label of data/contract.py except "image"
and returns samples in the format of data/contract.py.
"""

from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset
from torchvision.transforms import v2

from data.contract import SAMPLE_SPEC
from utils.constants import DATASET_DIR, IMAGENET_MEAN, IMAGENET_STD

PREPARED_DIR = DATASET_DIR / "prepared"
LABEL_KEYS = [key for key in SAMPLE_SPEC if key != "image"]

# Crop jitter (train only): shift up to 5% of the side, resize by up to 5%
MAX_SHIFT, MAX_SCALE = 0.05, 0.05

NORMALIZE = v2.Compose([v2.ToDtype(torch.float32, scale=True), v2.Normalize(IMAGENET_MEAN, IMAGENET_STD)])
AUGMENT = v2.Compose([
    v2.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.3, hue=0.05),
    v2.RandomApply([v2.GaussianBlur(5, sigma=(0.1, 2.0))], p=0.3),
    v2.RandomGrayscale(p=0.1),
    NORMALIZE,
    v2.RandomErasing(p=0.3, scale=(0.02, 0.1)),
])


def jitter_crop(image, bbox_info, K, shift, scale):
    """Move the crop window by shift * side and resize it by scale, updating bbox_info.

    The new window is cut from the stored crop, so scale > 1 leaves a thin black border.
    3D labels do not change: only the window on the image moves.
    """
    S = image.shape[0]
    (dx, dy), (b0, b1, b2) = shift, bbox_info.tolist()
    # Maps a pixel of the new crop to a pixel of the stored crop
    M = np.float32([[scale, 0, S * (0.5 + dx - 0.5 * scale)], [0, scale, S * (0.5 + dy - 0.5 * scale)]])
    image = cv2.warpAffine(image, M, (S, S), flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP)
    fx_over_fy = float(K[0, 0] / K[1, 1])
    return image, torch.tensor([b0 + dx * b2, b1 + dy * b2 * fx_over_fy, b2 * scale])


class DexYCBDataset(Dataset):
    def __init__(self, split, data_dir=None, augment=None):
        self.dir = Path(data_dir or PREPARED_DIR)
        self.labels = torch.load(self.dir / f"{split}.pt")
        self.augment = split == "train" if augment is None else augment

    def __len__(self):
        return len(self.labels["frame_id"])

    def __getitem__(self, i):
        sample = {key: self.labels[key][i].to(SAMPLE_SPEC[key][1]) for key in LABEL_KEYS}
        frame_id = self.labels["frame_id"][i]
        image = cv2.cvtColor(cv2.imread(str(self.dir / "crops" / f"{frame_id}.jpg")), cv2.COLOR_BGR2RGB)

        if self.augment:
            shift = ((torch.rand(2) * 2 - 1) * MAX_SHIFT).tolist()
            scale = 1 + (torch.rand(()).item() * 2 - 1) * MAX_SCALE
            image, sample["bbox_info"] = jitter_crop(image, sample["bbox_info"], sample["K"], shift, scale)

        image = torch.from_numpy(image).permute(2, 0, 1)
        sample["image"] = AUGMENT(image) if self.augment else NORMALIZE(image)
        sample["frame_id"] = frame_id
        return sample
