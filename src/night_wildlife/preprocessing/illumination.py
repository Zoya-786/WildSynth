"""Visual illumination features and timestamp comparison for camera-trap images."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import pandas as pd
from PIL import Image

from night_wildlife.common.config import compute_dict_fingerprint

FEATURE_VERSION = "visual-features-v1"
DOMAINS = ("day", "night", "twilight", "uncertain")
EXIF_TAGS = {
    272: "camera_model", 37385: "flash", 33434: "exposure_time", 34855: "iso",
    37384: "light_source", 36867: "datetime_original", 271: "camera_make",
    41989: "focal_length_35mm",
}


@dataclass
class PixelQualityStats:
    brightness_mean: float | None = None
    brightness_std: float | None = None
    brightness_percentiles: str = ""
    brightness_p10: float | None = None
    brightness_p25: float | None = None
    brightness_p50: float | None = None
    brightness_p75: float | None = None
    brightness_p90: float | None = None
    contrast: float | None = None
    dark_pixel_ratio: float | None = None
    very_dark_pixel_ratio: float | None = None
    bright_pixel_ratio: float | None = None
    color_difference: float | None = None
    saturation_mean: float | None = None
    saturation_median: float | None = None
    grayscale_pixel_ratio: float | None = None
    center_brightness: float | None = None
    surround_brightness: float | None = None
    region_brightness_range: float | None = None
    blur_score: float | None = None
    brightness_level: str = "unknown"
    is_grayscale_like: bool | None = None
    extra: dict[str, Any] = field(default_factory=dict)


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
    image_path: Path | Image.Image,
    thumbnail_max_side: int = 256,
    dark_pixel_threshold: int = 40,
    grayscale_diff_threshold: float = 5.0,
    brightness_thresholds: dict[str, float] | None = None,
    compute_blur: bool = True,
    *,
    very_dark_pixel_threshold: int = 20,
    bright_pixel_threshold: int = 150,
    grayscale_min_pixel_ratio: float = 0.92,
    grayscale_max_mean_saturation: float = 0.12,
    crop_margins: tuple[float, float, float, float] = (0, 0, 0, 0),
    inspect_exif: bool = True,
) -> PixelQualityStats:
    """Compute image statistics on a bounded thumbnail without changing the source."""
    if not isinstance(image_path, Image.Image):
        try:
            with Image.open(image_path) as image:
                return compute_pixel_quality_stats(
                    image, thumbnail_max_side, dark_pixel_threshold, grayscale_diff_threshold,
                    brightness_thresholds, compute_blur,
                    very_dark_pixel_threshold=very_dark_pixel_threshold,
                    bright_pixel_threshold=bright_pixel_threshold,
                    grayscale_min_pixel_ratio=grayscale_min_pixel_ratio,
                    grayscale_max_mean_saturation=grayscale_max_mean_saturation,
                    crop_margins=crop_margins, inspect_exif=inspect_exif,
                )
        except OSError:
            return PixelQualityStats()
    if not 1 <= thumbnail_max_side <= 512:
        raise ValueError("thumbnail_max_side must be between 1 and 512")
    left, top, right, bottom = crop_margins
    if min(crop_margins) < 0 or left + right > 0.5 or top + bottom > 0.5:
        raise ValueError("crop_margins must be nonnegative and retain at least half of each dimension")
    width, height = image_path.size
    box = (int(width * left), int(height * top), width - int(width * right), height - int(height * bottom))
    image = image_path.crop(box) if any(crop_margins) else image_path
    scale = min(1.0, thumbnail_max_side / max(image.size))
    size = tuple(max(1, round(side * scale)) for side in image.size)
    rgb = np.asarray(image.convert("RGB").resize(size, Image.Resampling.BILINEAR), dtype=np.float32)
    gray = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    p5, p10, p25, p50, p75, p90, p95 = np.percentile(gray, [5, 10, 25, 50, 75, 90, 95])
    mean = float(gray.mean())
    r, g, b = rgb.transpose(2, 0, 1)
    diff = (abs(r - g) + abs(g - b) + abs(b - r)) / 3
    maximum = rgb.max(axis=2)
    saturation = (maximum - rgb.min(axis=2)) / np.maximum(maximum, 1e-6)
    gray_ratio = float((diff <= grayscale_diff_threshold).mean())
    h, w = gray.shape
    center = np.zeros(gray.shape, dtype=bool)
    center[h // 4:h - h // 4, w // 4:w - w // 4] = True
    surround = gray[~center]
    regions = [part for rows in np.array_split(gray, 3, axis=0)
               for part in np.array_split(rows, 3, axis=1) if part.size]
    region_means = [float(part.mean()) for part in regions]
    histogram = np.histogram(gray.clip(0, 255), bins=8, range=(0, 256))[0] / gray.size
    extra = {f"brightness_hist_{i}": float(value) for i, value in enumerate(histogram)}
    extra.update(read_exif(image_path) if inspect_exif else {})
    return PixelQualityStats(
        brightness_mean=mean, brightness_std=float(gray.std()),
        brightness_percentiles=",".join(f"{value:.1f}" for value in (p5, p25, p50, p75, p95)),
        brightness_p10=float(p10), brightness_p25=float(p25), brightness_p50=float(p50),
        brightness_p75=float(p75), brightness_p90=float(p90), contrast=float(p95 - p5),
        dark_pixel_ratio=float((gray < dark_pixel_threshold).mean()),
        very_dark_pixel_ratio=float((gray < very_dark_pixel_threshold).mean()),
        bright_pixel_ratio=float((gray >= bright_pixel_threshold).mean()),
        color_difference=float(diff.mean()), saturation_mean=float(saturation.mean()),
        saturation_median=float(np.median(saturation)), grayscale_pixel_ratio=gray_ratio,
        center_brightness=float(gray[center].mean()),
        surround_brightness=float(surround.mean()) if surround.size else mean,
        region_brightness_range=max(region_means) - min(region_means),
        blur_score=float(cv2.Laplacian(gray.astype(np.uint8), cv2.CV_64F).var()) if compute_blur else None,
        brightness_level=classify_brightness_level(mean, **(brightness_thresholds or {})),
        is_grayscale_like=bool(diff.mean() <= grayscale_diff_threshold
                               and gray_ratio >= grayscale_min_pixel_ratio
                               and saturation.mean() <= grayscale_max_mean_saturation),
        extra=extra,
    )


def read_exif(image: Image.Image) -> dict[str, Any]:
    """Read descriptive EXIF fields, including Pillow's nested Exif IFD."""
    try:
        exif = image.getexif()
        tags = dict(exif)
        if 34665 in tags:
            tags.update(exif.get_ifd(34665))
    except (OSError, ValueError, TypeError, SyntaxError, OverflowError):
        return {"exif_present": False, "exif_read_error": True}
    fields = {"exif_present": bool(tags), "exif_read_error": False}
    for tag, name in EXIF_TAGS.items():
        value = tags.get(tag)
        if value is None:
            continue
        if name == "flash":
            if isinstance(value, int) and 0 <= value <= 127:
                fields["exif_flash_fired"] = bool(value & 1)
        fields[f"exif_{name}"] = str(value)
    return fields


def illumination_fields(
    domain: str, brightness_level: str, grayscale_like: bool,
    *, ir_like: bool | None = None, extreme: bool | None = None,
) -> dict[str, Any]:
    """Derive compatibility fields and independent appearance attributes."""
    ir = (domain == "night" and grayscale_like) if ir_like is None else ir_like
    extreme = brightness_level == "extremely_dark" if extreme is None else extreme
    kind = domain
    if domain == "night":
        kind = "night_extreme_low_light" if extreme else ("night_ir_like" if ir else "night_rgb")
    elif domain == "day":
        kind = "day_low_light" if brightness_level in {"low_light", "extremely_dark"} else "day_normal"
    return {
        "final_illumination_domain": domain, "illumination_type": kind, "is_night": domain == "night",
        "grayscale_like": grayscale_like, "ir_like": ir, "is_ir_like": ir, "extreme_low_light": extreme,
    }


def classify_illumination(
    px: PixelQualityStats, timestamp_condition: str = "uncertain",
    rules: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Apply provisional visual rules. Use the timestamp only to report disagreement."""
    rules = rules or {}
    domain, strength, evidence = "uncertain", "weak", "ambiguous_visual_evidence"
    gray = px.is_grayscale_like is True
    artificial = False
    if px.brightness_mean is None:
        evidence = "unreadable_pixels"
    else:
        artificial = (
            px.dark_pixel_ratio >= rules.get("spotlight_dark_ratio", 0.55)
            and px.brightness_p90 >= rules.get("spotlight_p90", 105)
            and px.contrast >= rules.get("spotlight_contrast", 90)
            and px.region_brightness_range >= rules.get("spotlight_region_range", 40)
        )
        flash = px.extra.get("exif_flash_fired") is True
        if artificial:
            domain, strength, evidence = "night", "strong", "dark_surround_and_localized_bright_regions"
        elif (not gray and px.brightness_p25 >= rules.get("day_p25", 95)
              and px.saturation_mean >= rules.get("day_saturation", 0.08)):
            domain, strength, evidence = "day", "strong", "distributed_bright_color"
        elif (gray and px.dark_pixel_ratio >= rules.get("mono_dark_ratio", 0.70)
              and px.contrast >= rules.get("mono_min_contrast", 45)
              and px.region_brightness_range >= rules.get("mono_region_range", 18)):
            domain, strength, evidence = "night", "strong", "dark_monochrome_with_localized_contrast"
        if flash:
            evidence += "|exif_flash_fired"
            if domain == "day":
                domain, strength = "uncertain", "weak"
    return {
        **illumination_fields(domain, px.brightness_level, gray),
        "visual_condition": domain, "illumination_confidence": strength, "confidence_type": "heuristic",
        "illumination_source": "visual_rules", "illumination_evidence": evidence,
        "illumination_review_status": "pending", "artificial_lighting_evidence": artificial,
        "timestamp_disagreement": timestamp_condition != domain if domain != "uncertain" and timestamp_condition != "uncertain" else None,
        "classification_version": "visual-rules-v1",
    }


def preliminary_predictions(frame: pd.DataFrame, rules: dict[str, float]) -> pd.DataFrame:
    """Recompute the rule outputs from cached features after threshold changes."""
    predictions = []
    version = "visual-rules-v1-" + compute_dict_fingerprint(rules)[:12]
    stats_fields = [key for key in PixelQualityStats.__dataclass_fields__ if key != "extra"]
    for row in frame.itertuples(index=False):
        px = PixelQualityStats(**{key: getattr(row, key) for key in stats_fields},
                               extra={"exif_flash_fired": row.exif_flash_fired})
        if pd.isna(px.brightness_mean):
            px.brightness_mean = None
        px.is_grayscale_like = pd.notna(px.is_grayscale_like) and bool(px.is_grayscale_like)
        fields = classify_illumination(px, row.timestamp_condition, rules)
        fields["classification_version"] = version
        predictions.append(fields)
    return pd.DataFrame(predictions, index=frame.index)
