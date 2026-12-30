"""Download and extract the DexYCB files into dataset/dexycb.

Usage, from the root of the repository:
    python -m utils.download calibration models   # 1.4 GB, needed by everyone
    python -m utils.download subject01            # 12 GB, needed to prepare the data
"""

import argparse
import subprocess

import gdown

from utils.constants import CALIBRATION_DIR, DEXYCB_DIR, OBJECT_MODELS_DIR, SUBJECT

# name -> (Google Drive id, extracted folder)
FILES = {
    "calibration": ("1UAwVKT4Rgb1fLcFoa1o71_-0NtSvvLAQ", CALIBRATION_DIR),
    "models": ("1cAzlQBpcTatI5ykYQ8ziQiHLUG_a_UpM", OBJECT_MODELS_DIR),
    "subject01": ("1Ehh92wDE3CWAiKG7E9E73HjN2Xk2XfEk", DEXYCB_DIR / SUBJECT),
}


def download(name):
    file_id, folder = FILES[name]
    # Written only after a complete extraction, so an interrupted one is repeated
    done = DEXYCB_DIR / f".{name}_done"
    if done.exists() and folder.exists():
        print(f"{name}: already in {folder}")
        return
    DEXYCB_DIR.mkdir(parents=True, exist_ok=True)
    archive = DEXYCB_DIR / f"{name}.tar.gz"
    if gdown.download(id=file_id, output=str(archive)) is None:
        raise RuntimeError(f"{name}: download failed (Google Drive quota?), try again later")
    subprocess.run(["tar", "-xzf", archive, "-C", DEXYCB_DIR], check=True)
    archive.unlink()
    done.touch()
    print(f"{name}: extracted to {folder}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("names", nargs="+", choices=FILES)
    for name in parser.parse_args().names:
        download(name)
