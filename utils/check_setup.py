"""Check that the shared setup is complete.

Usage, from the root of the repository:
    python -m utils.check_setup
"""

import sys
from importlib import import_module

import torch

from data.contract import check_batch, fake_batch
from utils.calibration import load_betas, load_intrinsics
from utils.constants import (
    CALIBRATION_DIR,
    DEXYCB_DIR,
    MANO_DIR,
    NUM_SCENES,
    NUM_VERTICES,
    OBJECT_MODELS_DIR,
    SERIALS,
    SUBJECT,
    YCB_CLASSES,
)


def check_contract():
    check_batch(fake_batch())
    return "fake batch is valid"


def check_libraries():
    for name in ("cv2", "gdown", "pandas", "pyrender", "rtree", "smplx", "trimesh", "wandb"):
        import_module(name)
    return f"Python {sys.version.split()[0]}, torch {torch.__version__}"


def check_calibration():
    for serial in SERIALS:
        load_intrinsics(serial)
    calib = next(CALIBRATION_DIR.glob("mano_*subject-01_*")).name.removeprefix("mano_")
    assert load_betas(calib).shape == (10,)
    return f"{len(SERIALS)} cameras"


def check_object_models():
    missing = [n for n in YCB_CLASSES.values() if not (OBJECT_MODELS_DIR / n / "textured_simple.obj").exists()]
    assert not missing, f"missing meshes: {missing}"
    return f"{len(YCB_CLASSES)} meshes"


def check_mano():
    import smplx

    for name, is_rhand in (("MANO_RIGHT.pkl", True), ("MANO_LEFT.pkl", False)):
        layer = smplx.MANOLayer(str(MANO_DIR / name), is_rhand=is_rhand)
        assert layer().vertices.shape == (1, NUM_VERTICES, 3)
    return "right and left hand"


def check_gpu():
    assert torch.cuda.is_available(), "no GPU (Runtime > Change runtime type > T4 GPU)"
    return torch.cuda.get_device_name()


def check_subject():
    scenes = [p for p in (DEXYCB_DIR / SUBJECT).iterdir() if p.is_dir()]
    assert len(scenes) == NUM_SCENES, f"{len(scenes)} scenes instead of {NUM_SCENES}"
    return f"{NUM_SCENES} scenes"


# (name, function, required)
CHECKS = [
    ("data contract", check_contract, True),
    ("libraries", check_libraries, True),
    ("calibration", check_calibration, True),
    ("object models", check_object_models, True),
    ("MANO", check_mano, True),
    ("GPU", check_gpu, False),
    ("DexYCB subject 01", check_subject, False),
]

if __name__ == "__main__":
    failed = False
    for name, check, required in CHECKS:
        try:
            status, message = "OK", check()
        except Exception as error:
            status, message = ("MISSING" if required else "optional"), f"{type(error).__name__}: {error}"
            failed |= required
        print(f"[{status:^8}] {name}: {message}")
    sys.exit(failed)
