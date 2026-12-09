"""Download required pretrained SAM ViT-H weights to the configured checkpoint path."""

from __future__ import annotations

import argparse
import urllib.request
from pathlib import Path

from silhouette_svg.config import settings

SAM_VIT_H_URL = "https://dl.fbaipublicfiles.com/segment_anything/sam_vit_h_4b8939.pth"


def download_sam_weights(destination: Path | None = None, force: bool = False) -> Path:
    """Download the official Meta AI SAM ViT-H checkpoint if not already present."""
    target = destination or settings.sam_checkpoint
    target.parent.mkdir(parents=True, exist_ok=True)

    if target.exists() and not force:
        print(f"SAM checkpoint already exists at: {target}")
        return target

    print(f"Downloading SAM ViT-H checkpoint to {target} ...")
    tmp_target = target.with_suffix(".pth.part")

    def _report_progress(block_num: int, block_size: int, total_size: int) -> None:
        if total_size <= 0:
            return
        downloaded = min(block_num * block_size, total_size)
        pct = downloaded * 100.0 / total_size
        print(f"\rProgress: {pct:5.1f}% ({downloaded / 1e6:.1f} / {total_size / 1e6:.1f} MB)", end="")

    urllib.request.urlretrieve(SAM_VIT_H_URL, str(tmp_target), reporthook=_report_progress)
    print()
    tmp_target.replace(target)
    print(f"Download complete: {target}")
    return target


def main() -> None:
    parser = argparse.ArgumentParser(description="Download pretrained SAM ViT-H weights.")
    parser.add_argument("--output", type=Path, default=None, help="Override destination path.")
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists.")
    args = parser.parse_args()
    download_sam_weights(destination=args.output, force=args.force)


if __name__ == "__main__":
    main()
