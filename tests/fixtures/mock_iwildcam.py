"""Programmatic generator for representative mock iWildCam 2022 + MegaDetector fixtures."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image


def _save_solid_image(
    path: Path,
    rgb: tuple[int, int, int],
    size: tuple[int, int] = (64, 48),
    add_box: bool = True,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    arr = np.zeros((size[1], size[0], 3), dtype=np.uint8)
    arr[:, :] = rgb
    if add_box:
        # Draw a contrasting rectangle so blur/contrast/mask tests have signal
        x0, y0, x1, y1 = size[0] // 4, size[1] // 4, (3 * size[0]) // 4, (3 * size[1]) // 4
        arr[y0:y1, x0:x1] = [min(255, c + 60) for c in rgb]
    Image.fromarray(arr, mode="RGB").save(path)


def create_mock_iwildcam_dataset(root: Path) -> Path:
    """Create a rich small iWildCam-like dataset covering edge cases for CPU tests."""
    train_dir = root / "train"
    masks_dir = root / "instance-masks"
    meta_dir = root / "metadata"
    train_dir.mkdir(parents=True, exist_ok=True)
    masks_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    categories = [
        {"id": 0, "name": "empty"},
        {"id": 380, "name": "mazama temama"},       # deer -> 0
        {"id": 378, "name": "odocoileus virginianus"},  # deer -> 0
        {"id": 90, "name": "loxodonta africana"},   # elephant -> 1
        {"id": 10, "name": "leopardus pardalis"},   # ocelot -> 2
        {"id": 6, "name": "puma concolor"},         # puma -> 3
        {"id": 24, "name": "panthera onca"},        # jaguar -> 4
        {"id": 111, "name": "equus quagga"},        # zebra -> 5
        {"id": 154, "name": "panthera tigris"},     # rare tiger
    ]

    # 12 locations so splitting can isolate train/val/test cleanly,
    # including duplicate content across two locations and multi-frame sequences.
    image_specs: list[dict[str, Any]] = [
        # Day deer (loc 1, seq 1)
        {"id": "img_01", "file": "img_01.jpg", "loc": 1, "seq": "s1", "fn": 0, "dt": "2020-05-01 10:15:00.000", "cats": [380], "rgb": (150, 140, 110), "md": [("1", "0.92", ["0.2", "0.2", "0.3", "0.4"])]},
        # Night IR-like deer (loc 1, seq 1)
        {"id": "img_02", "file": "img_02.jpg", "loc": 1, "seq": "s1", "fn": 1, "dt": "2020-05-01 23:10:00.000", "cats": [378, 378], "rgb": (90, 90, 90), "md": [("1", 0.88, [0.1, 0.2, 0.4, 0.4])]},
        # Night RGB elephant (loc 2, seq 2)
        {"id": "img_03", "file": "img_03.jpg", "loc": 2, "seq": "s2", "fn": 0, "dt": "2020-05-02 01:30:00.000", "cats": [90], "rgb": (20, 35, 15), "md": [("1", "0.95", ["0.1", "0.1", "0.5", "0.6"])]},
        # Day ocelot (loc 3, seq 3)
        {"id": "img_04", "file": "img_04.jpg", "loc": 3, "seq": "s3", "fn": 0, "dt": "2020-05-03 14:00:00.000", "cats": [10], "rgb": (160, 130, 100), "md": [("1", "0.85", ["0.85", "0.80", "0.30", "0.30"])]},  # partially OOB box
        # Night puma (loc 4, seq 4) - multiple animal boxes (tests conservative vs permissive)
        {"id": "img_05", "file": "img_05.jpg", "loc": 4, "seq": "s4", "fn": 0, "dt": "2020-05-04 22:00:00.000", "cats": [6], "rgb": (40, 40, 40), "md": [("1", "0.91", ["0.1", "0.1", "0.2", "0.2"]), ("1", "0.82", ["0.5", "0.5", "0.2", "0.2"])]},
        # Twilight jaguar (loc 5, seq 5)
        {"id": "img_06", "file": "img_06.jpg", "loc": 5, "seq": "s5", "fn": 0, "dt": "2020-05-05 18:30:00.000", "cats": [24], "rgb": (70, 80, 95), "md": [("1", "0.89", ["0.3", "0.3", "0.3", "0.3"])]},
        # Day zebra (loc 6, seq 6) + person box to exclude
        {"id": "img_07", "file": "img_07.jpg", "loc": 6, "seq": "s6", "fn": 0, "dt": "2020-05-06 09:00:00.000", "cats": [111], "rgb": (170, 175, 160), "md": [("1", "0.93", ["0.25", "0.25", "0.4", "0.4"]), ("2", "0.98", ["0.05", "0.05", "0.1", "0.2"])]},
        # Night zebra (loc 7, seq 7)
        {"id": "img_08", "file": "img_08.jpg", "loc": 7, "seq": "s7", "fn": 0, "dt": "2020-05-07 02:15:00.000", "cats": [111], "rgb": (18, 18, 18), "md": [("1", "0.84", ["0.2", "0.2", "0.4", "0.4"])]},
        # Night deer (loc 8, seq 8)
        {"id": "img_09", "file": "img_09.jpg", "loc": 8, "seq": "s8", "fn": 0, "dt": "2020-05-08 21:45:00.000", "cats": [380], "rgb": (25, 25, 25), "md": [("1", "0.90", ["0.3", "0.2", "0.3", "0.3"])]},
        # Day elephant (loc 9, seq 9)
        {"id": "img_10", "file": "img_10.jpg", "loc": 9, "seq": "s9", "fn": 0, "dt": "2020-05-09 11:00:00.000", "cats": [90], "rgb": (180, 160, 140), "md": [("1", "0.94", ["0.2", "0.2", "0.4", "0.4"])]},
        # Night ocelot (loc 10, seq 10)
        {"id": "img_11", "file": "img_11.jpg", "loc": 10, "seq": "s10", "fn": 0, "dt": "2020-05-10 23:55:00.000", "cats": [10], "rgb": (22, 22, 22), "md": [("1", "0.86", ["0.2", "0.3", "0.3", "0.3"])]},
        # Night jaguar (loc 11, seq 11)
        {"id": "img_12", "file": "img_12.jpg", "loc": 11, "seq": "s11", "fn": 0, "dt": "2020-05-11 03:00:00.000", "cats": [24], "rgb": (15, 20, 30), "md": [("1", "0.87", ["0.2", "0.2", "0.3", "0.3"])]},
        # Day empty accepted (loc 12, seq 12) - low conf animal det 0.10 < 0.20
        {"id": "img_13", "file": "img_13.jpg", "loc": 12, "seq": "s12", "fn": 0, "dt": "2020-05-12 12:00:00.000", "cats": [0], "rgb": (140, 140, 130), "md": [("1", "0.10", ["0.2", "0.2", "0.2", "0.2"])]},
        # Night empty rejected (loc 12, seq 13) - high conf animal det 0.65 >= 0.20
        {"id": "img_14", "file": "img_14.jpg", "loc": 12, "seq": "s13", "fn": 0, "dt": "2020-05-12 22:30:00.000", "cats": [0], "rgb": (30, 30, 30), "md": [("1", "0.65", ["0.2", "0.2", "0.2", "0.2"])]},
        # Night empty accepted (loc 2, seq 14) - no detections
        {"id": "img_15", "file": "img_15.jpg", "loc": 2, "seq": "s14", "fn": 0, "dt": "2020-05-13 00:30:00.000", "cats": [0], "rgb": (12, 12, 12), "md": None},
        # Multi-species ambiguous (loc 3, seq 15)
        {"id": "img_16", "file": "img_16.jpg", "loc": 3, "seq": "s15", "fn": 0, "dt": "2020-05-14 15:00:00.000", "cats": [380, 90], "rgb": (130, 130, 120), "md": [("1", "0.90", ["0.1", "0.1", "0.3", "0.3"])]},
        # Rare tiger (loc 4, seq 16) - preserved in master, excluded from baseline
        {"id": "img_17", "file": "img_17.jpg", "loc": 4, "seq": "s16", "fn": 0, "dt": "2020-05-15 21:00:00.000", "cats": [154], "rgb": (35, 35, 35), "md": [("1", "0.92", ["0.2", "0.2", "0.4", "0.4"])]},
        # Missing file on disk (loc 5, seq 17)
        {"id": "img_18", "file": "img_18_missing.jpg", "loc": 5, "seq": "s17", "fn": 0, "dt": "2020-05-16 10:00:00.000", "cats": [380], "rgb": None, "md": [("1", "0.90", ["0.2", "0.2", "0.3", "0.3"])]},
        # Corrupt/truncated JPEG (loc 6, seq 18)
        {"id": "img_19", "file": "img_19_corrupt.jpg", "loc": 6, "seq": "s18", "fn": 0, "dt": "2020-05-17 10:00:00.000", "cats": [380], "rgb": "corrupt", "md": [("1", "0.90", ["0.2", "0.2", "0.3", "0.3"])]},
        # Duplicate content of img_01 across loc 13 (tests duplicate-content isolation)
        {"id": "img_20", "file": "img_20_dup.jpg", "loc": 13, "seq": "s19", "fn": 0, "dt": "2020-05-01 10:15:00.000", "cats": [380], "rgb": "copy_img_01", "md": [("1", "0.92", ["0.2", "0.2", "0.3", "0.4"])]},
        # Invalid timestamp & zero-area / low-conf boxes (loc 14, seq 20)
        {"id": "img_21", "file": "img_21.png", "loc": 14, "seq": "s20", "fn": 0, "dt": "not-a-timestamp", "cats": [6], "rgb": (110, 115, 120), "md": [("1", "0.80", ["0.2", "0.2", "0.0", "0.2"]), ("1", "0.40", ["0.2", "0.2", "0.3", "0.3"])]},
        # Additional puma & ocelot & jaguar across locations for split coverage
        {"id": "img_22", "file": "img_22.jpg", "loc": 15, "seq": "s21", "fn": 0, "dt": "2020-05-18 11:00:00.000", "cats": [6], "rgb": (150, 140, 120), "md": [("1", "0.88", ["0.2", "0.2", "0.3", "0.3"])]},
        {"id": "img_23", "file": "img_23.jpg", "loc": 16, "seq": "s22", "fn": 0, "dt": "2020-05-19 23:00:00.000", "cats": [6], "rgb": (25, 25, 25), "md": [("1", "0.89", ["0.2", "0.2", "0.3", "0.3"])]},
        {"id": "img_24", "file": "img_24.jpg", "loc": 17, "seq": "s23", "fn": 0, "dt": "2020-05-20 13:00:00.000", "cats": [24], "rgb": (145, 135, 125), "md": [("1", "0.91", ["0.2", "0.2", "0.3", "0.3"])]},
        {"id": "img_25", "file": "img_25.jpg", "loc": 18, "seq": "s24", "fn": 0, "dt": "2020-05-21 12:00:00.000", "cats": [10], "rgb": (160, 150, 130), "md": [("1", "0.90", ["0.2", "0.2", "0.3", "0.3"])]},
    ]

    images_json: list[dict[str, Any]] = []
    annotations_json: list[dict[str, Any]] = []
    md_images_json: list[dict[str, Any]] = []
    ann_counter = 1

    for spec in image_specs:
        img_path = train_dir / spec["file"]
        rgb = spec["rgb"]
        if isinstance(rgb, tuple):
            _save_solid_image(img_path, rgb)
        elif rgb == "corrupt":
            _save_solid_image(img_path, (120, 120, 120))
            raw_bytes = img_path.read_bytes()
            # Truncate JPEG to strip EOI and simulate premature end of data segment
            img_path.write_bytes(raw_bytes[: max(20, len(raw_bytes) // 2)])
        elif rgb == "copy_img_01":
            shutil.copy2(train_dir / "img_01.jpg", img_path)

        images_json.append(
            {
                "id": spec["id"],
                "file_name": spec["file"],
                "location": spec["loc"],
                "sub_location": 0,
                "seq_id": spec["seq"],
                "seq_frame_num": spec["fn"],
                "seq_num_frames": 1,
                "datetime": spec["dt"],
                "width": 64,
                "height": 48,
            }
        )

        for cat_id in spec["cats"]:
            annotations_json.append(
                {
                    "id": f"ann_{ann_counter:04d}",
                    "image_id": spec["id"],
                    "category_id": cat_id,
                }
            )
            ann_counter += 1

        if spec["md"] is not None:
            dets = []
            max_conf = 0.0
            for cat, conf, bbox in spec["md"]:
                dets.append({"category": cat, "conf": conf, "bbox": bbox})
                max_conf = max(max_conf, float(conf))
            md_images_json.append(
                {
                    "file": f"train/{spec['file']}",
                    "max_detection_conf": str(max_conf),
                    "detections": dets,
                }
            )

    # Also add a MegaDetector test/ entry to verify test/ entries are excluded from train matching
    md_images_json.append(
        {
            "file": "test/official_test_001.jpg",
            "max_detection_conf": "0.99",
            "detections": [{"category": "1", "conf": "0.99", "bbox": ["0.1", "0.1", "0.5", "0.5"]}],
        }
    )

    # Create two sample instance masks for img_01 and img_02
    for img_id in ("img_01", "img_02"):
        mask_arr = np.zeros((48, 64), dtype=np.uint8)
        mask_arr[12:36, 16:48] = 1
        Image.fromarray(mask_arr).save(masks_dir / f"{img_id}.png")

    (meta_dir / "iwildcam2022_train_annotations.json").write_text(
        json.dumps({"images": images_json, "annotations": annotations_json, "categories": categories}, indent=2),
        encoding="utf-8",
    )
    (meta_dir / "iwildcam2022_mdv4_detections.json").write_text(
        json.dumps({"images": md_images_json}, indent=2),
        encoding="utf-8",
    )
    (meta_dir / "gps_locations.json").write_text(
        json.dumps({"1": {"latitude": 10.5, "longitude": -84.2}}),
        encoding="utf-8",
    )
    return root
