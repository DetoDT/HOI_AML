"""Data format shared by the dataset, the models, the losses and the metrics.

Conventions:
- Lengths are in meters. Only the metrics convert to millimeters.
- 3D quantities are in the camera frame (x right, y down, z forward).
- Everything is in canonical right-hand space. For left hands the image, the hand and
  the object are mirrored with S = diag(-1, 1, 1): t' = S t, R' = S R S.
  Predictions are mirrored back before computing metrics or rendering.
- Quaternions are (w, x, y, z), unit norm. Note that pose.npz stores (x, y, z, w).
- Joints follow the DexYCB order (utils.constants.JOINT_NAMES).

Change this file only after agreeing with the whole group.
"""

import torch

from utils.constants import (
    CROP_SIZE,
    NUM_JOINTS,
    NUM_MANO_ROTATIONS,
    NUM_OBJECTS,
    NUM_VERTICES,
    WRIST,
)

# What the Dataset returns: key -> (shape of one sample, dtype).
# "frame_id" is also returned: the string "scene/serial/frame", e.g.
# "20200709_145132/836212060125/000040".
SAMPLE_SPEC = {
    "image": ((3, CROP_SIZE, CROP_SIZE), torch.float32),  # ImageNet-normalized crop
    "K": ((3, 3), torch.float32),  # intrinsics of the original 640x480 image
    # ((cx - ppx) / fx, (cy - ppy) / fy, side / fx) of the square crop, in pixels of the
    # original image. The sign of the first value is flipped for mirrored samples.
    "bbox_info": ((3,), torch.float32),
    "is_right": ((), torch.bool),  # False if the sample was mirrored
    "obj_id": ((), torch.int64),  # active object, in [0, NUM_OBJECTS)
    "hand_rot": ((NUM_MANO_ROTATIONS, 3, 3), torch.float32),  # absolute MANO rotations
    "hand_trans": ((3,), torch.float32),  # wrist position
    "verts": ((NUM_VERTICES, 3), torch.float32),
    "joints": ((NUM_JOINTS, 3), torch.float32),
    "obj_rot": ((4,), torch.float32),
    "obj_trans": ((3,), torch.float32),
    "contact": ((NUM_VERTICES,), torch.float32),  # 1 if within CONTACT_THRESHOLD
}

# What the models return, with the same names and conventions as the ground truth.
PREDICTION_KEYS = ("verts", "joints", "hand_rot", "hand_trans", "obj_rot", "obj_trans")
CONTACT_PREDICTION_KEYS = ("contact_logits",)  # (B, NUM_VERTICES)


def fake_batch(batch_size=4, seed=0):
    """Random batch with valid shapes, types and ranges, to develop without the dataset.

    The values are not geometrically consistent with each other (e.g. "contact" does not
    match the distance between hand and object).
    """
    g = torch.Generator().manual_seed(seed)
    B = batch_size

    rotations, _ = torch.linalg.qr(torch.randn(B, NUM_MANO_ROTATIONS, 3, 3, generator=g))
    rotations = rotations * torch.linalg.det(rotations)[..., None, None]  # det = +1

    hand_trans = torch.randn(B, 3, generator=g) * 0.1 + torch.tensor([0.0, 0.0, 0.85])
    joints = hand_trans[:, None] + torch.randn(B, NUM_JOINTS, 3, generator=g) * 0.04
    joints[:, WRIST] = hand_trans

    return {
        "image": torch.randn(B, 3, CROP_SIZE, CROP_SIZE, generator=g),
        "K": torch.tensor([[615.0, 0, 320], [0, 615, 240], [0, 0, 1]]).repeat(B, 1, 1),
        "bbox_info": torch.rand(B, 3, generator=g) * 0.4,
        "is_right": torch.rand(B, generator=g) > 0.5,
        "obj_id": torch.randint(0, NUM_OBJECTS, (B,), generator=g),
        "hand_rot": rotations,
        "hand_trans": hand_trans,
        "verts": hand_trans[:, None] + torch.randn(B, NUM_VERTICES, 3, generator=g) * 0.04,
        "joints": joints,
        "obj_rot": torch.nn.functional.normalize(torch.randn(B, 4, generator=g), dim=-1),
        "obj_trans": hand_trans + torch.randn(B, 3, generator=g) * 0.05,
        "contact": (torch.rand(B, NUM_VERTICES, generator=g) < 0.1).float(),
        "frame_id": [f"fake_scene/fake_camera/{i:06d}" for i in range(B)],
    }


def check_batch(batch):
    """Raise an AssertionError if a batch does not follow the conventions above."""
    B = len(batch["frame_id"])
    for key, (shape, dtype) in SAMPLE_SPEC.items():
        assert key in batch, f"missing key: {key}"
        value = batch[key]
        assert value.shape == (B, *shape), f"{key}: shape {tuple(value.shape)}, expected {(B, *shape)}"
        assert value.dtype == dtype, f"{key}: dtype {value.dtype}, expected {dtype}"
        assert torch.isfinite(value).all(), f"{key}: NaN or infinite values"

    eye = torch.eye(3, device=batch["hand_rot"].device)
    R = batch["hand_rot"]
    assert torch.allclose(R @ R.transpose(-1, -2), eye.expand_as(R), atol=1e-3), "hand_rot: not orthonormal"
    assert (torch.linalg.det(R) > 0).all(), "hand_rot: reflection (det < 0), check the mirroring"
    norm = batch["obj_rot"].norm(dim=-1)
    assert torch.allclose(norm, torch.ones_like(norm), atol=1e-3), "obj_rot: quaternion not normalized"
    assert torch.allclose(batch["joints"][:, WRIST], batch["hand_trans"], atol=1e-3), "hand_trans: not the wrist"
    for key in ("hand_trans", "obj_trans"):
        z = batch[key][:, 2]
        assert ((z > 0.1) & (z < 3)).all(), f"{key}: depth outside 0.1-3 m, check the units"
    assert ((batch["obj_id"] >= 0) & (batch["obj_id"] < NUM_OBJECTS)).all(), "obj_id: out of range"
    contact = batch["contact"]
    assert ((contact == 0) | (contact == 1)).all(), "contact: not binary"
    assert (contact.sum(dim=1) > 0).all(), "contact: frame without contact, it should be filtered out"
