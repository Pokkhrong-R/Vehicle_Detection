"""Extract upright rotated vehicle crops from OBB datasets for fine-grained classifier training."""

from __future__ import annotations

import argparse
import math
from pathlib import Path
from typing import Tuple

import cv2
import numpy as np

from vehicle_detection.classifier.cropper import extract_rotated_obb_crop
from vehicle_detection.data.map_datasets import parse_dota_line
from vehicle_detection.taxonomy import Taxonomy
from vehicle_detection.types import OBBDetection


def polygon_to_obb(
    coords: list[float], coarse_id: int, coarse_name: str
) -> OBBDetection:
    """Convert 8-point polygon [x1,y1..x4,y4] into OBBDetection via minAreaRect."""
    pts = np.array(coords, dtype=np.float32).reshape(4, 2)
    (cx, cy), (w, h), angle_deg = cv2.minAreaRect(pts)
    return OBBDetection(
        cx=float(cx),
        cy=float(cy),
        width=max(1.0, float(w)),
        height=max(1.0, float(h)),
        angle_rad=math.radians(float(angle_deg)),
        coarse_id=coarse_id,
        coarse_name=coarse_name,
        conf=1.0,
    )


def extract_crops_from_directory(
    images_dir: Path,
    labels_dir: Path,
    output_dir: Path,
    dataset_name: str,
    taxonomy: Taxonomy,
    output_size: int = 128,
    min_crop_px: int = 24,
    min_sharpness: float = 20.0,
) -> Tuple[int, int]:
    """Extract upright crops organized as output_dir/<fine_species>/<stem>_<idx>.jpg."""
    saved = 0
    rejected = 0
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in image_exts:
            continue
        lbl_path = labels_dir / f"{img_path.stem}.txt"
        if not lbl_path.exists():
            continue

        frame = cv2.imread(str(img_path))
        if frame is None:
            continue

        with open(lbl_path, "r", encoding="utf-8") as f:
            for idx, line in enumerate(f):
                parsed = parse_dota_line(line)
                if parsed is None:
                    continue
                coords, raw_label = parsed
                mapped = taxonomy.map_dataset_label(dataset_name, raw_label)
                if mapped is None:
                    continue
                coarse_id, coarse_name, fine_species = mapped
                if fine_species is None:
                    continue

                det = polygon_to_obb(coords, coarse_id=coarse_id, coarse_name=coarse_name)
                crop_res = extract_rotated_obb_crop(
                    frame_bgr=frame,
                    det=det,
                    min_crop_px=min_crop_px,
                    min_sharpness=min_sharpness,
                    output_size=output_size,
                )
                if not crop_res.is_valid or crop_res.image_bgr is None:
                    rejected += 1
                    continue

                cls_dir = output_dir / fine_species
                cls_dir.mkdir(parents=True, exist_ok=True)
                out_file = cls_dir / f"{img_path.stem}_{idx:04d}.jpg"
                cv2.imwrite(str(out_file), crop_res.image_bgr)
                saved += 1

    return saved, rejected


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Extract rotated upright crops for fine-grained species classifier training."
    )
    parser.add_argument("--images-dir", required=True, type=Path)
    parser.add_argument("--labels-dir", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--dataset-name",
        required=True,
        choices=["fair1m", "dota", "vedai", "military_generic"],
    )
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml", type=Path)
    parser.add_argument("--output-size", type=int, default=128)
    parser.add_argument("--min-crop-px", type=int, default=24)
    parser.add_argument("--min-sharpness", type=float, default=20.0)
    args = parser.parse_args()

    taxonomy = Taxonomy.from_yaml(args.taxonomy)
    saved, rejected = extract_crops_from_directory(
        images_dir=args.images_dir,
        labels_dir=args.labels_dir,
        output_dir=args.output_dir,
        dataset_name=args.dataset_name,
        taxonomy=taxonomy,
        output_size=args.output_size,
        min_crop_px=args.min_crop_px,
        min_sharpness=args.min_sharpness,
    )
    print(f"[DONE] Saved {saved} upright crops | Rejected {rejected} (too small/blurry)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
