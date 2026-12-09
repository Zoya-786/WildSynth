"""Timestamp-based and pixel-level illumination and image quality analysis."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
from PIL import Image


@dataclass
class PixelQualityStats:
    brightness_mean: float | None
    brightness_std: float | None
    brightness_percentiles: str
    contrast: float | None
    dark_pixel_ratio: float | None
    color_difference: float | None
    saturation_mean: float | None
    blur_score: float | None
    brightness_level: str
    is_grayscale_like: bool | None


def parse_timestamp(dt_str: str | None) -> datetime | None:
    """Parse common camera-trap timestamp strings safely."""
    if not dt_str:
        return None
    text = str(dt_str).strip()
    if not text or text.lower() in {"nan", "none", "null", "unknown"}:
        return None
    for fmt in (
        "%Y-%m-%d %H:%M:%S.%f",
        "%Y-%m-%d %H:%M:%S",
        "%Y:%m:%d %H:%M:%S",
        "%Y-%m-%dT%H:%M:%S",
        "%Y-%m-%dT%H:%M:%S.%f",
    ):
        try:
            return datetime.strptime(text, fmt)
        except ValueError:
            continue
    return None


def classify_timestamp_condition(
    dt_str: str | None,
    day_start_hour: int = 6,
    day_end_hour: int = 18,
    night_start_hour: int = 20,
    night_end_hour: int = 5,
) -> str:
    """Classify timestamp heuristically into day, night, twilight, or uncertain."""
    dt = parse_timestamp(dt_str)
    if dt is None:
        return "uncertain"
    hour = dt.hour
    if day_start_hour <= hour < day_end_hour:
        return "day"
    if hour >= night_start_hour or hour < night_end_hour:
        return "night"
    return "twilight"


def classify_brightness_level(
    brightness_mean: float | None,
    extremely_dark_max: float = 30.0,
    low_light_max: float = 60.0,
    moderate_max: float = 100.0,
) -> str:
    """Categorize grayscale mean brightness (0..255)."""
    if brightness_mean is None or not np.isfinite(brightness_mean):
        return "unknown"
    if brightness_mean < extremely_dark_max:
        return "extremely_dark"
    if brightness_mean < low_light_max:
        return "low_light"
    if brightness_mean < moderate_max:
        return "moderate"
    return "bright"


def compute_pixel_quality_stats(
    image_path: Path,
    thumbnail_max_side: int = 256,
    dark_pixel_threshold: int = 40,
    grayscale_diff_threshold: float = 5.0,
    brightness_thresholds: dict[str, float] | None = None,
    compute_blur: bool = True,
) -> PixelQualityStats:
    """Compute brightness, contrast, float RGB difference, saturation, and blur on a thumbnail.

    Uses float32 RGB differences to avoid uint8 underflow/overflow.
    Does not modify the source image on disk.
    """
    thresholds = brightness_thresholds or {}
    try:
        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            rgb_img.thumbnail((thumbnail_max_side, thumbnail_max_side), Image.Resampling.BILINEAR)
            rgb = np.asarray(rgb_img, dtype=np.float32)

        if rgb.size == 0:
            raise ValueError("Empty pixel array")

        # Standard luminance grayscale (0..255)
        gray = 0.299 * rgb[:, :, 0] + 0.587 * rgb[:, :, 1] + 0.114 * rgb[:, :, 2]

        b_mean = float(np.mean(gray))
        b_std = float(np.std(gray))
        p5, p25, p50, p75, p95 = np.percentile(gray, [5, 25, 50, 75, 95])
        contrast = float(p95 - p5)
        dark_ratio = float(np.mean(gray < float(dark_pixel_threshold)))

        # Float RGB channel difference to prevent uint8 overflow
        r, g, b = rgb[:, :, 0], rgb[:, :, 1], rgb[:, :, 2]
        color_diff = float(
            np.mean((np.abs(r - g) + np.abs(g - b) + np.abs(r - b)) / 3.0)
        )
        is_gray_like = color_diff <= float(grayscale_diff_threshold)

        # Approximate HSV saturation
        max_c = np.max(rgb, axis=2)
        min_c = np.min(rgb, axis=2)
        sat = np.where(max_c > 0.0, (max_c - min_c) / np.maximum(max_c, 1e-6), 0.0)
        sat_mean = float(np.mean(sat))

        blur_score: float | None = None
        if compute_blur:
            gray_u8 = np.clip(gray, 0, 255).astype(np.uint8)
            blur_score = float(cv2.Laplacian(gray_u8, cv2.CV_64F).var())

        b_level = classify_brightness_level(
            b_mean,
            extremely_dark_max=float(thresholds.get("extremely_dark_max", 30.0)),
            low_light_max=float(thresholds.get("low_light_max", 60.0)),
            moderate_max=float(thresholds.get("moderate_max", 100.0)),
        )

        pct_str = f"{p5:.1f},{p25:.1f},{p50:.1f},{p75:.1f},{p95:.1f}"
        return PixelQualityStats(
            brightness_mean=round(b_mean, 3),
            brightness_std=round(b_std, 3),
            brightness_percentiles=pct_str,
            contrast=round(contrast, 3),
            dark_pixel_ratio=round(dark_ratio, 4),
            color_difference=round(color_diff, 3),
            saturation_mean=round(sat_mean, 4),
            blur_score=round(blur_score, 3) if blur_score is not None else None,
            brightness_level=b_level,
            is_grayscale_like=is_gray_like,
        )
    except Exception:
        return PixelQualityStats(
            brightness_mean=None,
            brightness_std=None,
            brightness_percentiles="",
            contrast=None,
            dark_pixel_ratio=None,
            color_difference=None,
            saturation_mean=None,
            blur_score=None,
            brightness_level="unknown",
            is_grayscale_like=None,
        )


def classify_illumination(
    timestamp_condition: str,
    brightness_level: str,
    is_grayscale_like: bool | None,
) -> dict[str, Any]:
    """Combine timestamp heuristic and pixel appearance into transparent illumination fields.

    Important research integrity rule:
    Grayscale appearance does NOT prove infrared capture; `night_ir_like` strictly denotes
    night-timestamp images with grayscale-like pixel appearance pending manual verification.
    """
    is_ir_like = False
    review_status = "heuristic_auto"

    if timestamp_condition == "night":
        if is_grayscale_like is True:
            illumination_type = "night_ir_like"
            is_ir_like = True
        else:
            illumination_type = "night_rgb"
        is_night = True
    elif timestamp_condition == "day":
        if brightness_level in {"extremely_dark", "low_light"}:
            illumination_type = "day_low_light"
            review_status = "needs_clock_or_visual_review"
        else:
            illumination_type = "day_normal"
        is_night = False
    elif timestamp_condition == "twilight":
        illumination_type = "twilight"
        is_night = False
    else:
        # Missing/invalid timestamp: remain explicitly uncertain rather than guessing day/night
        illumination_type = "uncertain"
        is_night = False
        review_status = "missing_timestamp_review"

    return {
        "illumination_type": illumination_type,
        "is_ir_like": is_ir_like,
        "is_night": is_night,
        "illumination_review_status": review_status,
    }
