"""Image integrity verification (existence, extension, Pillow verify, strict full decode)."""

from __future__ import annotations

import warnings
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable

import cv2
import numpy as np
from PIL import Image, ImageFile


@dataclass
class IntegrityResult:
    file_exists: bool
    integrity_status: str  # valid | missing | invalid_extension | corrupted | truncated_warning | zero_dims
    integrity_error: str
    width: int | None
    height: int | None
    effective_image_path: str


def check_jpeg_eoi_marker(path: Path) -> bool:
    """Check whether a JPEG file ends with the JPEG EOI marker (0xFF 0xD9)."""
    try:
        size = path.stat().st_size
        if size < 4:
            return False
        with path.open("rb") as f:
            f.seek(max(0, size - 16))
            tail = f.read()
        return b"\xff\xd9" in tail
    except OSError:
        return False


def verify_single_image(
    image_path: Path,
    allowed_extensions: Iterable[str] = (".jpg", ".jpeg", ".png"),
    strict_decode: bool = True,
    capture_warnings: bool = True,
    damaged_handling: str = "exclude",
    enable_repair_copy: bool = False,
    repaired_dir: Path | None = None,
    on_decoded: Callable[[Image.Image], None] | None = None,
) -> IntegrityResult:
    """Run multi-stage integrity check on a single image without modifying the original."""
    if not image_path.exists() or not image_path.is_file():
        return IntegrityResult(
            file_exists=False,
            integrity_status="missing",
            integrity_error="file_not_found",
            width=None,
            height=None,
            effective_image_path="",
        )

    ext = image_path.suffix.lower()
    allowed = {e.lower() for e in allowed_extensions}
    if ext not in allowed:
        return IntegrityResult(
            file_exists=True,
            integrity_status="invalid_extension",
            integrity_error=f"unsupported_extension:{ext}",
            width=None,
            height=None,
            effective_image_path=str(image_path),
        )

    prev_truncated = ImageFile.LOAD_TRUNCATED_IMAGES
    ImageFile.LOAD_TRUNCATED_IMAGES = False

    try:
        with warnings.catch_warnings(record=True) as caught_warnings:
            if capture_warnings:
                warnings.simplefilter("always")

            # Stage 1: Header & structural check via Pillow verify()
            with Image.open(image_path) as img:
                img.verify()

            # Stage 2: Full pixel decode via Pillow
            with Image.open(image_path) as img:
                width, height = img.size
                if width <= 0 or height <= 0:
                    return IntegrityResult(
                        file_exists=True,
                        integrity_status="zero_dims",
                        integrity_error=f"invalid_dimensions:{width}x{height}",
                        width=width,
                        height=height,
                        effective_image_path=str(image_path),
                    )
                if strict_decode:
                    img.load()
                if on_decoded is not None:
                    on_decoded(img)

            # Stage 3: Strict JPEG EOI check + OpenCV decode check for truncated JPEGs
            if strict_decode and ext in {".jpg", ".jpeg"} and not check_jpeg_eoi_marker(image_path):
                raise ValueError("missing_jpeg_eoi_marker_premature_end")

            if strict_decode:
                arr = cv2.imread(str(image_path), cv2.IMREAD_UNCHANGED)
                if arr is None or arr.size == 0:
                    raise ValueError("opencv_decode_failed")

            if caught_warnings:
                msg = "; ".join(str(w.message) for w in caught_warnings)
                return IntegrityResult(
                    file_exists=True,
                    integrity_status="truncated_warning",
                    integrity_error=msg[:300],
                    width=width,
                    height=height,
                    effective_image_path=str(image_path),
                )

        return IntegrityResult(
            file_exists=True,
            integrity_status="valid",
            integrity_error="",
            width=width,
            height=height,
            effective_image_path=str(image_path),
        )

    except Exception as exc:
        err_msg = f"{type(exc).__name__}: {exc}"[:300]
        eff_path = str(image_path)
        status = "corrupted"

        if damaged_handling == "repair_copy" and enable_repair_copy and repaired_dir is not None:
            repaired_path = _attempt_repair_copy(image_path, repaired_dir)
            if repaired_path is not None:
                eff_path = str(repaired_path)
                status = "repaired_copy"

        return IntegrityResult(
            file_exists=True,
            integrity_status=status,
            integrity_error=err_msg,
            width=None,
            height=None,
            effective_image_path=eff_path,
        )
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_truncated


def _attempt_repair_copy(src: Path, repaired_dir: Path) -> Path | None:
    """Optionally create a re-encoded copy of a truncated image without touching original."""
    prev_truncated = ImageFile.LOAD_TRUNCATED_IMAGES
    try:
        ImageFile.LOAD_TRUNCATED_IMAGES = True
        with Image.open(src) as img:
            rgb = img.convert("RGB")
            arr = np.asarray(rgb)
            if arr.size == 0:
                return None
            repaired_dir.mkdir(parents=True, exist_ok=True)
            dst = repaired_dir / src.name
            rgb.save(dst, format="JPEG", quality=95)
            return dst
    except Exception:
        return None
    finally:
        ImageFile.LOAD_TRUNCATED_IMAGES = prev_truncated
