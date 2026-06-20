"""Download the pre-trained OpenPose Caffe weights.

The ``.prototxt`` network definitions are small and committed to the repo, but
the ``.caffemodel`` weight files are ~200 MB each and therefore git-ignored.
Run this script once to fetch them into the ``models/`` directory::

    python scripts/download_models.py            # download all models
    python scripts/download_models.py --model coco

The official weights are hosted by the CMU Perceptual Computing Lab. If a URL
becomes unavailable, see docs/models.md for alternative mirrors.
"""

from __future__ import annotations

import argparse
import os
import sys
import urllib.request

# Official CMU OpenPose model download locations.
MODEL_URLS = {
    "coco": (
        "pose_iter_440000.caffemodel",
        "http://posefs1.perception.cs.cmu.edu/OpenPose/models/"
        "pose/coco/pose_iter_440000.caffemodel",
    ),
    "mpi": (
        "pose_iter_160000.caffemodel",
        "http://posefs1.perception.cs.cmu.edu/OpenPose/models/"
        "pose/mpi/pose_iter_160000.caffemodel",
    ),
}


def _report(block_num: int, block_size: int, total_size: int) -> None:
    """Print a simple percentage progress bar for urlretrieve."""
    if total_size <= 0:
        return
    downloaded = block_num * block_size
    percent = min(100, downloaded * 100 // total_size)
    sys.stdout.write(f"\r  {percent:3d}%  ({downloaded // (1024 * 1024)} MB)")
    sys.stdout.flush()


def download(model: str, models_dir: str) -> None:
    """Download one model's weights into ``models_dir`` if not already present."""
    filename, url = MODEL_URLS[model]
    dest = os.path.join(models_dir, filename)
    if os.path.isfile(dest):
        print(f"[skip] {filename} already exists.")
        return
    print(f"[download] {model}: {url}")
    urllib.request.urlretrieve(url, dest, _report)
    print(f"\n[done] Saved to {dest}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download OpenPose weights.")
    parser.add_argument(
        "--model", choices=list(MODEL_URLS) + ["all"], default="all",
        help="Which model weights to download.",
    )
    parser.add_argument(
        "--models-dir", default="models", help="Destination directory.",
    )
    args = parser.parse_args(argv)

    os.makedirs(args.models_dir, exist_ok=True)
    targets = list(MODEL_URLS) if args.model == "all" else [args.model]
    for model in targets:
        download(model, args.models_dir)
    return 0


if __name__ == "__main__":
    sys.exit(main())
