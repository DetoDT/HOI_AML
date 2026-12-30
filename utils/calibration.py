"""Camera and hand calibration of DexYCB."""

import numpy as np
import yaml

from utils.constants import CALIBRATION_DIR, IMAGE_HEIGHT, IMAGE_WIDTH


def load_intrinsics(serial):
    """Return the 3x3 color intrinsics of a camera, for 640x480 images."""
    path = CALIBRATION_DIR / "intrinsics" / f"{serial}_{IMAGE_WIDTH}x{IMAGE_HEIGHT}.yml"
    with open(path) as f:
        # safe_load fails here: the file contains Python tuples
        color = yaml.load(f, Loader=yaml.FullLoader)["color"]
    return np.array(
        [[color["fx"], 0, color["ppx"]], [0, color["fy"], color["ppy"]], [0, 0, 1]],
        dtype=np.float32,
    )


def load_betas(mano_calib):
    """Return the 10 MANO shape parameters, given meta.yml["mano_calib"][0]."""
    with open(CALIBRATION_DIR / f"mano_{mano_calib}" / "mano.yml") as f:
        return np.array(yaml.safe_load(f)["betas"], dtype=np.float32)
