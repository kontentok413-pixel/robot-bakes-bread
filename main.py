#!/usr/bin/env python3
"""Copies the pre-rendered entry.png to the output directory with PNG validation."""

import os
import shutil
import struct
import sys
from pathlib import Path

MAX_BYTES = 1024 * 1024
EXPECTED_WIDTH = 1024
EXPECTED_HEIGHT = 1024
PNG_SIGNATURE = b"\x89PNG\r\n\x1a\n"


def validate_png(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing entry image: {path}")

    size = path.stat().st_size
    if size <= 0 or size > MAX_BYTES:
        raise ValueError(f"Invalid PNG size {size} bytes (must be 1..{MAX_BYTES})")

    with path.open("rb") as f:
        header = f.read(24)

    if len(header) < 24 or header[:8] != PNG_SIGNATURE or header[12:16] != b"IHDR":
        raise ValueError(f"File is not a valid PNG: {path}")

    width, height = struct.unpack(">II", header[16:24])
    if (width, height) != (EXPECTED_WIDTH, EXPECTED_HEIGHT):
        raise ValueError(
            f"Invalid PNG dimensions {width}x{height} (expected {EXPECTED_WIDTH}x{EXPECTED_HEIGHT})"
        )


def main() -> int:
    src = Path(__file__).resolve().parent / "entry.png"
    validate_png(src)

    out_dir = Path(os.environ.get("MAKEFUN_OUTPUT_DIR", "/output"))
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / "entry.png"
    shutil.copyfile(src, dst)
    validate_png(dst)
    print(f"Wrote {dst} ({dst.stat().st_size} bytes, {EXPECTED_WIDTH}x{EXPECTED_HEIGHT})")
    return 0


if __name__ == "__main__":
    sys.exit(main())
