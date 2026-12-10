"""Evaluation metrics, illumination-subset evaluation, FP/FN inspection, and baseline comparison."""

from __future__ import annotations

import logging
import time
from pathlib import Path
from typing import Any

import pandas as pd
import yaml
from PIL import Image, ImageDraw

from night_wildlife.common.config import ProjectConfig
from night_wildlife.common.io_utils import ensure_dir, read_json, write_json
from night_wildlife.datasets.yolo_builder import yolo_label_path

logger = logging.getLogger(__name__)


def compute_f1_score(precision: float, recall: float) -> float:
    """Compute F1-score as the harmonic mean of precision and recall."""
    denom = precision + recall
    return (2.0 * precision * recall / denom) if denom > 0.0 else 0.0


def inspect_test_ground_truth_provenance(cfg: ProjectConfig) -> dict[str, Any]:
    """Report whether test annotations are unreviewed pseudo-labels or human-verified."""
    test_csv = cfg.splits_dir / "test_manifest.csv"
    if not test_csv.exists():
        return {"gt_provenance": "unknown", "counts": {}}
    df = pd.read_csv(test_csv, dtype={"image_id": str})
    counts = df["annotation_review_status"].fillna("unknown").value_counts().to_dict()
    verified_statuses = {"independently_verified"}
    all_verified = all(k in verified_statuses for k in counts.keys()) if counts else False
    any_verified = any(k in verified_statuses for k in counts.keys())

    if all_verified:
        label = "independently_verified"
    elif any_verified:
        label = "mixed_pseudo_and_verified"
    elif any(k in {"reviewed", "corrected"} for k in counts):
        label = "provisional_with_reviewed_or_corrected_boxes"
    else:
        label = "provisional_pseudo_label"
    return {"gt_provenance": label, "review_status_counts": counts}


def summarize_subset_support(
    cfg: ProjectConfig, subset_yaml: Path
) -> dict[str, Any]:
    """Count images, boxes, and per-class support for an evaluation YAML without running a GPU."""
    data = yaml.safe_load(subset_yaml.read_text(encoding="utf-8"))
    base = Path(data["path"])
    val_ref = Path(data["val"])
    manifest = val_ref if val_ref.is_absolute() else (base / val_ref)
    names = {int(k): str(v) for k, v in data["names"].items()}

    if not manifest.exists():
        return {"num_images": 0, "num_boxes": 0, "per_class_boxes": {}, "per_class_images": {}, "names": names}

    img_paths = [Path(ln.strip()) for ln in manifest.read_text(encoding="utf-8").splitlines() if ln.strip()]
    per_class_boxes = {cid: 0 for cid in names}
    per_class_images = {cid: 0 for cid in names}
    total_boxes = 0

    for img_p in img_paths:
        lbl_p = yolo_label_path(img_p)
        if not lbl_p.exists():
            continue
        lines = [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
        seen_in_img = set()
        for ln in lines:
            cid = int(ln.split()[0])
            if cid in per_class_boxes:
                per_class_boxes[cid] += 1
                seen_in_img.add(cid)
            total_boxes += 1
        for cid in seen_in_img:
            per_class_images[cid] += 1

    return {
        "num_images": len(img_paths),
        "num_boxes": total_boxes,
        "per_class_boxes": per_class_boxes,
        "per_class_images": per_class_images,
        "names": names,
    }


def _resolve_weights_path(cfg: ProjectConfig, experiment_name: str, weights_override: Path | None) -> Path:
    if weights_override is not None:
        return weights_override
    candidates = [
        cfg.checkpoints_dir / experiment_name / "best.pt",
        cfg.experiments_dir / experiment_name / "train" / "weights" / "best.pt",
        cfg.project_root / "checkpoints" / experiment_name / "best.pt",
    ]
    for c in candidates:
        if c.exists():
            return c
    raise FileNotFoundError(
        f"Could not find trained weights for {experiment_name}. Checked: {[str(c) for c in candidates]}"
    )


def evaluate_experiment(
    cfg: ProjectConfig,
    experiment_name: str,
    weights_path: Path | None = None,
    subsets: tuple[str, ...] | None = None,
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate a trained baseline detector across all configured test subsets."""
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise RuntimeError(
            "ultralytics is required to run model evaluation. Execute evaluation on the NVIDIA server."
        ) from exc

    resolved_weights = _resolve_weights_path(cfg, experiment_name, weights_path)
    eval_cfg = cfg.training.get("evaluation", {})
    eff_device = device if device is not None else cfg.training.get("training", {}).get("device", 0)
    imgsz = int(eval_cfg.get("imgsz", 640))
    batch = int(eval_cfg.get("batch", 16))
    conf = float(eval_cfg.get("conf", 0.25))
    iou = float(eval_cfg.get("iou", 0.50))
    max_det = int(eval_cfg.get("max_det", 100))

    eval_out_dir = ensure_dir(cfg.reports_dir / "evaluation" / experiment_name)
    gt_prov = inspect_test_ground_truth_provenance(cfg)
    model = YOLO(str(resolved_weights))

    if subsets is None:
        subsets = ("night", "all", *sorted(
            path.stem.removeprefix("dataset_eval_") for path in cfg.yolo_dir.glob("dataset_eval_*.yaml")
            if path.stem not in {"dataset_eval_night", "dataset_eval_all"}
        ))
    subset_results: dict[str, Any] = {}
    for sub_name in subsets:
        sub_yaml = cfg.yolo_dir / f"dataset_eval_{sub_name}.yaml"
        if not sub_yaml.exists():
            subset_results[sub_name] = {"status": "missing_yaml", "yaml": str(sub_yaml)}
            continue

        support = summarize_subset_support(cfg, sub_yaml)
        if support["num_images"] == 0:
            subset_results[sub_name] = {
                "status": "skipped_empty_subset",
                "support": support,
            }
            continue

        t0 = time.perf_counter()
        metrics = model.val(
            data=str(sub_yaml.resolve()),
            imgsz=imgsz,
            batch=batch,
            conf=conf,
            iou=iou,
            max_det=max_det,
            device=eff_device,
            project=str(eval_out_dir.resolve()),
            name=f"val_{sub_name}",
            exist_ok=True,
            plots=True,
        )
        elapsed_s = time.perf_counter() - t0

        box = metrics.box
        mp = float(getattr(box, "mp", 0.0))
        mr = float(getattr(box, "mr", 0.0))
        map50 = float(getattr(box, "map50", 0.0))
        map5095 = float(getattr(box, "map", 0.0))
        f1 = compute_f1_score(mp, mr)

        # Per-class metrics handling absent classes explicitly
        per_class: list[dict[str, Any]] = []
        ap_class_index = list(getattr(box, "ap_class_index", []))
        ap50_arr = list(getattr(box, "ap50", []))
        ap_arr = list(getattr(box, "ap", []))
        p_arr = list(getattr(box, "p", [])) if hasattr(box, "p") else []
        r_arr = list(getattr(box, "r", [])) if hasattr(box, "r") else []

        idx_pos = {int(c): i for i, c in enumerate(ap_class_index)}
        for cid, cname in support["names"].items():
            sup_boxes = support["per_class_boxes"].get(cid, 0)
            sup_imgs = support["per_class_images"].get(cid, 0)
            if sup_boxes == 0 or cid not in idx_pos:
                per_class.append(
                    {
                        "class_id": cid,
                        "species": cname,
                        "support_images": sup_imgs,
                        "support_boxes": sup_boxes,
                        "present_in_subset": sup_boxes > 0,
                        "precision": None,
                        "recall": None,
                        "ap50": None,
                        "ap50_95": None,
                        "note": "absent_in_subset" if sup_boxes == 0 else "not_evaluated",
                    }
                )
            else:
                pos = idx_pos[cid]
                p_val = float(p_arr[pos]) if pos < len(p_arr) else None
                r_val = float(r_arr[pos]) if pos < len(r_arr) else None
                per_class.append(
                    {
                        "class_id": cid,
                        "species": cname,
                        "support_images": sup_imgs,
                        "support_boxes": sup_boxes,
                        "present_in_subset": True,
                        "precision": round(p_val, 4) if p_val is not None else None,
                        "recall": round(r_val, 4) if r_val is not None else None,
                        "ap50": round(float(ap50_arr[pos]), 4) if pos < len(ap50_arr) else None,
                        "ap50_95": round(float(ap_arr[pos]), 4) if pos < len(ap_arr) else None,
                        "note": "",
                    }
                )

        # Save confusion matrix CSV if available
        cm = getattr(metrics, "confusion_matrix", None)
        if cm is not None and hasattr(cm, "matrix"):
            pd.DataFrame(cm.matrix).to_csv(
                eval_out_dir / f"confusion_matrix_{sub_name}.csv", index=False
            )

        speed_ms = getattr(metrics, "speed", {})
        subset_results[sub_name] = {
            "status": "evaluated",
            "gt_provenance": gt_prov["gt_provenance"],
            "illumination_provenance": {
                "night_reviewed": "blind_human_review",
                "night_inferred": "automatic",
                "night": "accepted_reviewed_and_inferred",
            }.get(sub_name, "see_frozen_test_manifest"),
            "num_images": support["num_images"],
            "num_boxes": support["num_boxes"],
            "precision": round(mp, 4),
            "recall": round(mr, 4),
            "f1_score": round(f1, 4),
            "f1_definition": "2 * mean_precision * mean_recall / (mean_precision + mean_recall)",
            "mAP50": round(map50, 4),
            "mAP50_95": round(map5095, 4),
            "eval_wall_seconds": round(elapsed_s, 2),
            "ultralytics_speed_ms": speed_ms,
            "per_class": per_class,
        }

    # Generate representative visual predictions + FP/FN audit on primary night test set
    n_vis = int(eval_cfg.get("save_visual_samples", 12))
    _generate_prediction_samples(
        model,
        cfg.yolo_dir / "manifests" / "test_night.txt",
        eval_out_dir / "visual_samples_night",
        support_names=summarize_subset_support(cfg, cfg.yolo_dir / "dataset_eval_night.yaml")["names"],
        conf=conf,
        iou=iou,
        device=eff_device,
        max_samples=n_vis,
    )

    train_summary_path = cfg.experiments_dir / experiment_name / "training_summary.json"
    train_summary = read_json(train_summary_path) if train_summary_path.exists() else {}

    report = {
        "experiment_name": experiment_name,
        "weights_path": str(resolved_weights),
        "gt_provenance": gt_prov,
        "evaluation_params": {"imgsz": imgsz, "batch": batch, "conf": conf, "iou": iou, "max_det": max_det},
        "training_budget": train_summary.get("training_budget", {}),
        "subsets": subset_results,
    }
    write_json(eval_out_dir / f"{experiment_name}_metrics.json", report)
    return report


def _generate_prediction_samples(
    model: Any,
    manifest_txt: Path,
    out_dir: Path,
    support_names: dict[int, str],
    conf: float,
    iou: float,
    device: Any,
    max_samples: int = 12,
) -> None:
    """Save visual prediction vs GT comparisons and flag FP/FN samples."""
    if not manifest_txt.exists() or max_samples <= 0:
        return
    paths = [ln.strip() for ln in manifest_txt.read_text(encoding="utf-8").splitlines() if ln.strip()][:max_samples]
    if not paths:
        return

    ensure_dir(out_dir)
    fp_dir = ensure_dir(out_dir / "false_positives")
    fn_dir = ensure_dir(out_dir / "false_negatives")

    preds = model.predict(source=paths, conf=conf, iou=iou, device=device, verbose=False)
    for img_str, res in zip(paths, preds):
        img_p = Path(img_str)
        lbl_p = img_p.parent.parent.parent / "labels" / img_p.parent.name / f"{img_p.stem}.txt"
        gt_lines = (
            [ln.strip() for ln in lbl_p.read_text(encoding="utf-8").splitlines() if ln.strip()]
            if lbl_p.exists()
            else []
        )
        pred_boxes = res.boxes

        with Image.open(img_p) as im:
            rgb = im.convert("RGB")
            w, h = rgb.size
            draw = ImageDraw.Draw(rgb)
            # Green: GT boxes
            for ln in gt_lines:
                cid, xc, yc, bw, bh = (float(x) for x in ln.split())
                x1, y1 = (xc - bw / 2.0) * w, (yc - bh / 2.0) * h
                x2, y2 = (xc + bw / 2.0) * w, (yc + bh / 2.0) * h
                draw.rectangle([x1, y1, x2, y2], outline=(0, 255, 0), width=2)
                draw.text((x1 + 2, y1 + 2), f"GT:{support_names.get(int(cid), int(cid))}", fill=(0, 255, 0))

            # Red: Predictions
            n_pred = len(pred_boxes) if pred_boxes is not None else 0
            if n_pred > 0:
                for xyxy, cls_id, pconf in zip(
                    pred_boxes.xyxy.tolist(), pred_boxes.cls.tolist(), pred_boxes.conf.tolist()
                ):
                    draw.rectangle(xyxy, outline=(255, 60, 60), width=2)
                    lbl = f"P:{support_names.get(int(cls_id), int(cls_id))} {pconf:.2f}"
                    draw.text((xyxy[0] + 2, max(0.0, xyxy[1] - 12)), lbl, fill=(255, 60, 60))

            rgb.save(out_dir / f"pred_{img_p.stem}.jpg", quality=90)
            if len(gt_lines) == 0 and n_pred > 0:
                rgb.save(fp_dir / f"fp_{img_p.stem}.jpg", quality=90)
            elif len(gt_lines) > 0 and n_pred == 0:
                rgb.save(fn_dir / f"fn_{img_p.stem}.jpg", quality=90)


def build_comparison_reports(
    cfg: ProjectConfig, reports: dict[str, dict[str, Any]]
) -> dict[str, Any]:
    """Build comparison CSV/JSON tables and plots from evaluated baseline reports."""
    comp_dir = ensure_dir(cfg.reports_dir / "evaluation")

    illum_rows: list[dict[str, Any]] = []
    species_rows: list[dict[str, Any]] = []
    overall_rows: list[dict[str, Any]] = []

    for exp_name, rep in reports.items():
        budget = rep.get("training_budget", {})
        primary = rep.get("subsets", {}).get("night", {})
        all_sub = rep.get("subsets", {}).get("all", {})
        overall_rows.append(
            {
                "experiment": exp_name,
                "gt_provenance": rep.get("gt_provenance", {}).get("gt_provenance", "unknown"),
                "train_images": budget.get("num_train_images"),
                "epochs": budget.get("epochs"),
                "total_steps": budget.get("total_optimization_steps"),
                "observed_optimizer_updates_this_session": budget.get("observed_optimizer_updates_this_session"),
                "training_resumed": budget.get("resumed"),
                "night_mAP50": primary.get("mAP50"),
                "night_mAP50_95": primary.get("mAP50_95"),
                "night_precision": primary.get("precision"),
                "night_recall": primary.get("recall"),
                "night_f1": primary.get("f1_score"),
                "all_mAP50": all_sub.get("mAP50"),
                "all_mAP50_95": all_sub.get("mAP50_95"),
            }
        )

        for sub_name, sub_data in rep.get("subsets", {}).items():
            illum_rows.append(
                {
                    "experiment": exp_name,
                    "subset": sub_name,
                    "status": sub_data.get("status"),
                    "num_images": sub_data.get("num_images", 0),
                    "num_boxes": sub_data.get("num_boxes", 0),
                    "precision": sub_data.get("precision"),
                    "recall": sub_data.get("recall"),
                    "f1_score": sub_data.get("f1_score"),
                    "mAP50": sub_data.get("mAP50"),
                    "mAP50_95": sub_data.get("mAP50_95"),
                }
            )
            for sp in sub_data.get("per_class", []):
                species_rows.append(
                    {
                        "experiment": exp_name,
                        "subset": sub_name,
                        **sp,
                    }
                )

    overall_df = pd.DataFrame(overall_rows)
    illum_df = pd.DataFrame(illum_rows)
    species_df = pd.DataFrame(species_rows)

    overall_df.to_csv(comp_dir / "overall_comparison.csv", index=False)
    illum_df.to_csv(comp_dir / "illumination_comparison.csv", index=False)
    species_df.to_csv(comp_dir / "per_species_comparison.csv", index=False)

    _plot_comparison_charts(cfg, illum_df, comp_dir)

    summary = {
        "experiments_compared": list(reports.keys()),
        "overall_comparison": overall_rows,
        "outputs_dir": str(comp_dir),
    }
    write_json(comp_dir / "evaluation_comparison_summary.json", summary)
    return summary


def _plot_comparison_charts(
    cfg: ProjectConfig, illum_df: pd.DataFrame, comp_dir: Path
) -> None:
    try:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError:
        logger.warning("matplotlib not installed; skipping evaluation comparison plots.")
        return

    # 1. Night & illumination subset mAP50 comparison
    ev_df = illum_df[illum_df["status"] == "evaluated"]
    if not ev_df.empty:
        piv = ev_df.pivot(index="subset", columns="experiment", values="mAP50")
        ax = piv.plot(kind="bar", figsize=(9, 5))
        ax.set_title("Baseline mAP@50 Across Illumination Subsets")
        ax.set_ylabel("mAP@50")
        ax.set_ylim(0.0, 1.0)
        plt.xticks(rotation=30, ha="right")
        plt.tight_layout()
        plt.savefig(comp_dir / "illumination_map50_comparison.png", dpi=150)
        plt.close()

    # 2. Training curves from Ultralytics results.csv if present
    fig, ax = plt.subplots(figsize=(8, 5))
    plotted = False
    for exp_name in ("baseline_A", "baseline_B"):
        res_csv = cfg.experiments_dir / exp_name / "train" / "results.csv"
        if res_csv.exists():
            rdf = pd.read_csv(res_csv)
            rdf.columns = [c.strip() for c in rdf.columns]
            map_col = next((c for c in rdf.columns if "mAP50(B)" in c or "metrics/mAP50" in c), None)
            if map_col and "epoch" in rdf.columns:
                ax.plot(rdf["epoch"], rdf[map_col], label=f"{exp_name} val mAP50")
                plotted = True
    if plotted:
        ax.set_title("Validation mAP@50 Training Curves")
        ax.set_xlabel("Epoch")
        ax.set_ylabel("mAP@50")
        ax.legend()
        fig.tight_layout()
        fig.savefig(comp_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def run_evaluation(
    cfg: ProjectConfig,
    experiments: tuple[str, ...] = ("baseline_A", "baseline_B"),
    device: str | None = None,
) -> dict[str, Any]:
    """Evaluate selected baseline experiments and produce comparison tables/charts."""
    reports: dict[str, dict[str, Any]] = {}
    fingerprint = read_json(cfg.yolo_dir / "build_fingerprint.json")["build_fingerprint"]
    for exp_name in experiments:
        summary = read_json(cfg.experiments_dir / exp_name / "training_summary.json")
        if summary.get("dataset_fingerprint") != fingerprint:
            raise ValueError(f"{exp_name} was trained using a different dataset build.")
    for exp_name in experiments:
        reports[exp_name] = evaluate_experiment(cfg, exp_name, device=device)
    return build_comparison_reports(cfg, reports)
