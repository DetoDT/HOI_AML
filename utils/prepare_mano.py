"""Convert the official MANO files to plain NumPy, so that they load without chumpy.

chumpy does not support recent versions of Python and NumPy. After this conversion
smplx (and therefore HaMeR) can read the files directly.

Usage, from the root of the repository:
    pip install --no-build-isolation chumpy
    python -m utils.prepare_mano --src /content/drive/MyDrive/mano

--src is the folder with MANO_RIGHT.pkl and MANO_LEFT.pkl, from https://mano.is.tue.mpg.de.
The MANO license does not allow redistribution: never commit or share these files.
"""

import argparse
import inspect
import pickle
from pathlib import Path

import numpy as np

from utils.constants import MANO_DIR


def patch_for_chumpy():
    """Restore the names, removed from NumPy and Python, that chumpy imports."""
    for name, value in dict(int=int, float=float, complex=complex, object=object, unicode=str, str=str).items():
        if name not in np.__dict__:
            setattr(np, name, value)
    if not hasattr(inspect, "getargspec"):
        inspect.getargspec = inspect.getfullargspec


def to_plain(value):
    if "chumpy" in str(type(value)):
        return np.array(value)
    if hasattr(value, "toarray"):  # scipy sparse matrix
        return value.toarray()
    return value


def convert(src, dst):
    # Only unpickle files downloaded from the official MANO website
    with open(src, "rb") as f:
        data = pickle.load(f, encoding="latin1")
    dst.parent.mkdir(parents=True, exist_ok=True)
    with open(dst, "wb") as f:
        pickle.dump({key: to_plain(value) for key, value in data.items()}, f)
    print(f"{src} -> {dst}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--src", type=Path, required=True)
    args = parser.parse_args()
    patch_for_chumpy()
    for name in ("MANO_RIGHT.pkl", "MANO_LEFT.pkl"):
        convert(args.src / name, MANO_DIR / name)
