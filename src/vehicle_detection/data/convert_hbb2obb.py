"""SAM-based HBB-to-OBB conversion wrapper (rfonod/hbb2obb) with strict geometric quality gates."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


@dataclass
class HBB2OBBFilterStats:
    files_processed: int = 0
    boxes_kept: int = 0
    small_boxes_dropped: int = 0
    area_ratio_dropped: int = 0
    axis_fallback_dropped: int = 0
    invalid_lines_dropped: int = 0
    images_dropped_missing_label: int = 0
    images_masked_missing_label: int = 0
    images_warned_missing_label: int = 0

    @property
    def total_dropped_boxes(self) -> int:
        return (
            self.small_boxes_dropped
            + self.area_ratio_dropped
            + self.axis_fallback_dropped
            + self.invalid_lines_dropped
        )


def _hbb_to_corners_norm(cx: float, cy: float, w: float, h: float) -> np.ndarray:
    x1, y1 = cx - w / 2.0, cy - h / 2.0
    x2, y2 = cx + w / 2.0, cy + h / 2.0
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype=np.float32)


def _is_exact_hbb_fallback(obb_pts_norm: np.ndarray, hbb_corners_norm: np.ndarray, tol: float = 1e-3) -> bool:
    """Detect naive 0-degree HBB->OBB fallback where OBB corners exactly match the input HBB rectangle."""
    # Compare sorted corners so vertex ordering differences don't fool the check
    obb_sorted = obb_pts_norm[np.lexsort((obb_pts_norm[:, 1], obb_pts_norm[:, 0]))]
    hbb_sorted = hbb_corners_norm[np.lexsort((hbb_corners_norm[:, 1], hbb_corners_norm[:, 0]))]
    return bool(np.max(np.abs(obb_sorted - hbb_sorted)) < tol)


def _parse_hbb_lines(hbb_label_path: Path) -> List[Tuple[int, float, float, float, float]]:
    boxes: List[Tuple[int, float, float, float, float]] = []
    if not hbb_label_path.exists():
        return boxes
    for line in hbb_label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
        parts = line.strip().split()
        if len(parts) == 5:
            try:
                boxes.append(
                    (
                        int(float(parts[0])),
                        float(parts[1]),
                        float(parts[2]),
                        float(parts[3]),
                        float(parts[4]),
                    )
                )
            except ValueError:
                continue
    return boxes


def _mask_dropped_regions_in_image(
    image_bgr: np.ndarray,
    dropped_boxes_px: List[Tuple[int, int, int, int]],
) -> np.ndarray:
    """Fill dropped vehicle regions with the image median BGR color to avoid Missing-Label FN penalties."""
    masked = image_bgr.copy()
    h, w = masked.shape[:2]
    fill_bgr = tuple(int(v) for v in np.median(masked.reshape(-1, 3), axis=0))
    for x1, y1, x2, y2 in dropped_boxes_px:
        cx1 = max(0, min(w - 1, x1))
        cy1 = max(0, min(h - 1, y1))
        cx2 = max(0, min(w, x2))
        cy2 = max(0, min(h, y2))
        if cx2 > cx1 and cy2 > cy1:
            cv2.rectangle(masked, (cx1, cy1), (cx2, cy2), fill_bgr, -1)
    return masked


def validate_and_filter_obb_file(
    obb_label_path: Path,
    hbb_label_path: Optional[Path],
    image_size: Tuple[int, int],
    output_label_path: Path,
    min_side_px: float = 20.0,
    min_area_ratio: float = 0.15,
    max_area_ratio: float = 1.35,
    reject_axis_aligned_fallback: bool = True,
    image_bgr: Optional[np.ndarray] = None,
    output_image_path: Optional[Path] = None,
    on_dropped_boxes: str = "warn",
    warn_dropped_per_image: int = 2,
) -> HBB2OBBFilterStats:
    """Validate SAM-generated 9-column YOLO-OBB boxes against size, area, and exact HBB fallback rules.

    Note on 0/90-degree vehicles:
        `_is_exact_hbb_fallback` ONLY rejects boxes whose 4 corners match the original input HBB
        rectangle within `tol=1e-3` (indicating SAM failed and copied the HBB verbatim). Genuine
        0-degree or 90-degree vehicles segmented tightly by SAM are preserved.

    Missing-label mitigation (`on_dropped_boxes`):
        - "warn": keep image/labels and count warning if dropped >= `warn_dropped_per_image`.
        - "drop_image": skip writing label & image if dropped >= `warn_dropped_per_image`.
        - "mask_objects": paint over dropped HBB/OBB regions in `output_image_path` with median color.
    """
    img_w, img_h = image_size
    stats = HBB2OBBFilterStats(files_processed=1)
    hbb_boxes = _parse_hbb_lines(hbb_label_path) if hbb_label_path else []

    kept_lines: List[str] = []
    dropped_boxes_px: List[Tuple[int, int, int, int]] = []
    raw_lines = obb_label_path.read_text(encoding="utf-8", errors="ignore").splitlines()

    def _record_drop_region(pts_px_arr: np.ndarray, hbb_idx: int) -> None:
        if hbb_idx < len(hbb_boxes):
            _, hcx, hcy, hw, hh = hbb_boxes[hbb_idx]
            x1 = int((hcx - hw / 2.0) * img_w)
            y1 = int((hcy - hh / 2.0) * img_h)
            x2 = int((hcx + hw / 2.0) * img_w)
            y2 = int((hcy + hh / 2.0) * img_h)
            dropped_boxes_px.append((x1, y1, x2, y2))
        else:
            dropped_boxes_px.append(
                (
                    int(np.min(pts_px_arr[:, 0])),
                    int(np.min(pts_px_arr[:, 1])),
                    int(np.max(pts_px_arr[:, 0])),
                    int(np.max(pts_px_arr[:, 1])),
                )
            )

    for idx, line in enumerate(raw_lines):
        parts = line.strip().split()
        if not parts:
            continue
        if len(parts) != 9:
            stats.invalid_lines_dropped += 1
            continue
        try:
            cls_id = int(float(parts[0]))
            coords_norm = [float(v) for v in parts[1:9]]
        except ValueError:
            stats.invalid_lines_dropped += 1
            continue

        pts_norm = np.array(coords_norm, dtype=np.float32).reshape(4, 2)
        pts_norm = np.clip(pts_norm, 0.0, 1.0)
        pts_px = pts_norm.copy()
        pts_px[:, 0] *= float(img_w)
        pts_px[:, 1] *= float(img_h)

        (_, _), (box_w, box_h), _ = cv2.minAreaRect(pts_px)
        short_side = min(float(box_w), float(box_h))
        if short_side < min_side_px:
            stats.small_boxes_dropped += 1
            _record_drop_region(pts_px, idx)
            continue

        # Cross-check against matching input HBB if available
        if idx < len(hbb_boxes):
            _, hcx, hcy, hw, hh = hbb_boxes[idx]
            hbb_corners = _hbb_to_corners_norm(hcx, hcy, hw, hh)
            if reject_axis_aligned_fallback and _is_exact_hbb_fallback(pts_norm, hbb_corners):
                stats.axis_fallback_dropped += 1
                _record_drop_region(pts_px, idx)
                continue

            hbb_area_px = max(1e-6, (hw * img_w) * (hh * img_h))
            obb_area_px = float(box_w) * float(box_h)
            ratio = obb_area_px / hbb_area_px
            if ratio < min_area_ratio or ratio > max_area_ratio:
                stats.area_ratio_dropped += 1
                _record_drop_region(pts_px, idx)
                continue

        flat = " ".join(f"{float(v):.6f}" for v in pts_norm.reshape(-1))
        kept_lines.append(f"{cls_id} {flat}")
        stats.boxes_kept += 1

    dropped_cnt = stats.total_dropped_boxes
    if dropped_cnt >= warn_dropped_per_image:
        stats.images_warned_missing_label += 1
        if on_dropped_boxes == "drop_image":
            stats.images_dropped_missing_label += 1
            stats.boxes_kept = 0
            return stats

    output_label_path.parent.mkdir(parents=True, exist_ok=True)
    output_label_path.write_text(
        "\n".join(kept_lines) + ("\n" if kept_lines else ""), encoding="utf-8"
    )

    if output_image_path is not None and image_bgr is not None:
        output_image_path.parent.mkdir(parents=True, exist_ok=True)
        if on_dropped_boxes == "mask_objects" and dropped_boxes_px:
            masked_img = _mask_dropped_regions_in_image(image_bgr, dropped_boxes_px)
            cv2.imwrite(str(output_image_path), masked_img)
            stats.images_masked_missing_label += 1
        else:
            cv2.imwrite(str(output_image_path), image_bgr)

    return stats


def _find_split_dirs(dataset_dir: Path) -> List[Tuple[str, Path, Path]]:
    """Locate (split_name, images_dir, labels_dir) pairs inside a Roboflow/YOLO directory."""
    splits: List[Tuple[str, Path, Path]] = []
    for split in ("train", "valid", "val", "test"):
        img_d = dataset_dir / split / "images"
        lbl_d = dataset_dir / split / "labels"
        if img_d.exists() and lbl_d.exists():
            splits.append((split, img_d, lbl_d))
    if not splits:
        img_d = dataset_dir / "images"
        lbl_d = dataset_dir / "labels"
        if img_d.exists() and lbl_d.exists():
            splits.append(("all", img_d, lbl_d))
    return splits


def run_hbb2obb_on_dataset(
    source_name: str,
    raw_dataset_dir: Path,
    converted_dataset_dir: Path,
    sam_model: str = "sam2.1_b",
    device: str = "cuda",
    min_side_px: float = 20.0,
    min_area_ratio: float = 0.15,
    max_area_ratio: float = 1.35,
    reject_axis_aligned_fallback: bool = True,
    on_dropped_boxes: str = "mask_objects",
    warn_dropped_per_image: int = 2,
) -> HBB2OBBFilterStats:
    """Invoke rfonod/hbb2obb on every split of an HBB dataset, then apply geometric quality gates."""
    if shutil.which("hbb2obb") is None:
        raise RuntimeError(
            "CLI 'hbb2obb' not found. Install rfonod/hbb2obb first:\n"
            "  pip install git+https://github.com/rfonod/hbb2obb.git"
        )

    splits = _find_split_dirs(raw_dataset_dir)
    if not splits:
        raise FileNotFoundError(f"No YOLO images/labels split directories found under {raw_dataset_dir}")

    converted_dataset_dir.mkdir(parents=True, exist_ok=True)
    # Copy data.yaml so downstream assembly retains source class names
    for yml in raw_dataset_dir.glob("*.yaml"):
        shutil.copy2(yml, converted_dataset_dir / yml.name)

    total = HBB2OBBFilterStats()
    for split_name, img_dir, hbb_lbl_dir in splits:
        tmp_raw_obb = converted_dataset_dir / "_tmp_sam_obb" / split_name
        out_img_dir = converted_dataset_dir / split_name / "images"
        out_lbl_dir = converted_dataset_dir / split_name / "labels"
        tmp_raw_obb.mkdir(parents=True, exist_ok=True)
        out_img_dir.mkdir(parents=True, exist_ok=True)
        out_lbl_dir.mkdir(parents=True, exist_ok=True)

        cmd = [
            "hbb2obb",
            "--images",
            str(img_dir),
            "--labels",
            str(hbb_lbl_dir),
            "--output",
            str(tmp_raw_obb),
            "--model",
            sam_model,
            "--device",
            device,
            "--format",
            "yolo",
        ]
        print(f"[HBB2OBB] Running SAM ({sam_model}) on {source_name}/{split_name}...")
        subprocess.run(cmd, check=True)

        # Filter SAM outputs and symlink images into converted_dataset_dir
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            raw_obb_txt = tmp_raw_obb / f"{img_path.stem}.txt"
            if not raw_obb_txt.exists():
                # Some versions write under tmp_raw_obb/labels/
                alt_txt = tmp_raw_obb / "labels" / f"{img_path.stem}.txt"
                if alt_txt.exists():
                    raw_obb_txt = alt_txt
                else:
                    continue

            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]

            dst_img = out_img_dir / img_path.name
            if dst_img.exists() or dst_img.is_symlink():
                dst_img.unlink()

            st = validate_and_filter_obb_file(
                obb_label_path=raw_obb_txt,
                hbb_label_path=hbb_lbl_dir / f"{img_path.stem}.txt",
                image_size=(w, h),
                output_label_path=out_lbl_dir / f"{img_path.stem}.txt",
                min_side_px=min_side_px,
                min_area_ratio=min_area_ratio,
                max_area_ratio=max_area_ratio,
                reject_axis_aligned_fallback=reject_axis_aligned_fallback,
                image_bgr=img if on_dropped_boxes == "mask_objects" else None,
                output_image_path=dst_img if on_dropped_boxes == "mask_objects" else None,
                on_dropped_boxes=on_dropped_boxes,
                warn_dropped_per_image=warn_dropped_per_image,
            )
            if st.images_dropped_missing_label == 0 and not dst_img.exists():
                try:
                    dst_img.symlink_to(img_path.resolve())
                except OSError:
                    shutil.copy2(img_path, dst_img)

            total.files_processed += st.files_processed
            total.boxes_kept += st.boxes_kept
            total.small_boxes_dropped += st.small_boxes_dropped
            total.area_ratio_dropped += st.area_ratio_dropped
            total.axis_fallback_dropped += st.axis_fallback_dropped
            total.invalid_lines_dropped += st.invalid_lines_dropped
            total.images_dropped_missing_label += st.images_dropped_missing_label
            total.images_masked_missing_label += st.images_masked_missing_label
            total.images_warned_missing_label += st.images_warned_missing_label

        shutil.rmtree(tmp_raw_obb, ignore_errors=True)

    print(
        f"[HBB2OBB DONE] {source_name}: files={total.files_processed} | kept={total.boxes_kept} "
        f"| dropped_small(<{min_side_px}px)={total.small_boxes_dropped} "
        f"| dropped_area={total.area_ratio_dropped} | dropped_exact_hbb_fallback={total.axis_fallback_dropped} "
        f"| missing_lbl_action={on_dropped_boxes} "
        f"(warned={total.images_warned_missing_label}, masked={total.images_masked_missing_label}, "
        f"dropped_imgs={total.images_dropped_missing_label})"
    )
    if total.images_warned_missing_label > 0:
        print(
            f"  [WARN] {total.images_warned_missing_label} image(s) in '{source_name}' had "
            f">= {warn_dropped_per_image} dropped boxes (handled via '{on_dropped_boxes}')."
        )
    return total


def main() -> int:
    parser = argparse.ArgumentParser(description="Convert 5-col HBB datasets to 9-col OBB via SAM.")
    parser.add_argument("--datasets-config", default="configs/datasets.yaml", type=Path)
    parser.add_argument("--inspection-json", required=True, type=Path)
    parser.add_argument("--raw-root", default=None, type=Path)
    parser.add_argument("--converted-root", default=None, type=Path)
    parser.add_argument("--sam-model", default=None, type=str)
    args = parser.parse_args()

    with open(args.datasets_config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    raw_root = args.raw_root or Path(cfg["workspace"]["raw_root"])
    converted_root = args.converted_root or Path(cfg["workspace"]["converted_root"])
    h_cfg = cfg.get("hbb2obb", {})
    sam_model = args.sam_model or str(h_cfg.get("sam_model", "sam2.1_b"))

    reports = json.loads(args.inspection_json.read_text(encoding="utf-8"))
    converted_any = False
    for r in reports:
        if not r.get("needs_hbb2obb"):
            print(f"[SKIP] {r['name']} (format={r['detected_format']} does not need HBB->OBB)")
            continue
        converted_any = True
        run_hbb2obb_on_dataset(
            source_name=r["name"],
            raw_dataset_dir=raw_root / r["name"],
            converted_dataset_dir=converted_root / r["name"],
            sam_model=sam_model,
            device=str(h_cfg.get("device", "cuda")),
            min_side_px=float(h_cfg.get("min_side_px", 20.0)),
            min_area_ratio=float(h_cfg.get("min_area_ratio", 0.15)),
            max_area_ratio=float(h_cfg.get("max_area_ratio", 1.35)),
            reject_axis_aligned_fallback=bool(h_cfg.get("reject_axis_aligned_fallback", True)),
            on_dropped_boxes=str(h_cfg.get("on_dropped_boxes", "mask_objects")),
            warn_dropped_per_image=int(h_cfg.get("warn_dropped_per_image", 2)),
        )

    if not converted_any:
        print("[INFO] No HBB datasets required SAM conversion.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
