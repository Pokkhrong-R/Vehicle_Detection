"""Generate a Visual QC contact sheet of random OBB-annotated samples before YOLO11-OBB training."""

from __future__ import annotations

import argparse
import math
import random
from pathlib import Path
from typing import List, Tuple

import cv2
import numpy as np

from vehicle_detection.data.inspect_datasets import IMAGE_EXTS
from vehicle_detection.taxonomy import Taxonomy


def _draw_yolo_obb_on_image(
    img_bgr: np.ndarray,
    label_path: Path,
    taxonomy: Taxonomy,
    title: str,
) -> np.ndarray:
    canvas = img_bgr.copy()
    h, w = canvas.shape[:2]

    if label_path.exists():
        for line in label_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            parts = line.strip().split()
            if len(parts) != 9:
                continue
            try:
                cid = int(float(parts[0]))
                coords = [float(v) for v in parts[1:9]]
            except ValueError:
                continue

            pts = np.array(coords, dtype=np.float32).reshape(4, 2)
            pts[:, 0] *= float(w)
            pts[:, 1] *= float(h)
            pts_int = pts.astype(np.int32)

            color = taxonomy.coarse_color(cid) if cid in taxonomy.coarse_classes else (0, 255, 0)
            name = taxonomy.coarse_name(cid) if cid in taxonomy.coarse_classes else f"cls_{cid}"

            cv2.polylines(canvas, [pts_int], isClosed=True, color=color, thickness=2, lineType=cv2.LINE_AA)
            anchor = (int(np.min(pts_int[:, 0])), max(14, int(np.min(pts_int[:, 1])) - 4))
            cv2.putText(
                canvas,
                name,
                anchor,
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                color,
                1,
                cv2.LINE_AA,
            )

    # Top banner with filename
    cv2.rectangle(canvas, (0, 0), (w, 22), (20, 20, 20), -1)
    cv2.putText(
        canvas,
        title[:48],
        (6, 15),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (240, 240, 240),
        1,
        cv2.LINE_AA,
    )
    return canvas


def create_visual_qc_grid(
    processed_root: Path,
    taxonomy: Taxonomy,
    output_path: Path,
    num_samples: int = 24,
    cols: int = 4,
    tile_size: int = 480,
    seed: int = 42,
) -> Path:
    """Sample random annotated images across train/val and save a contact-sheet JPG."""
    pairs: List[Tuple[Path, Path]] = []
    for split in ("train", "val"):
        img_dir = processed_root / "images" / split
        lbl_dir = processed_root / "labels" / split
        if not img_dir.exists():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if lbl_path.exists():
                pairs.append((img_path, lbl_path))

    if not pairs:
        raise FileNotFoundError(f"No annotated images found under {processed_root}/images/{{train,val}}")

    rng = random.Random(seed)
    chosen = rng.sample(pairs, k=min(num_samples, len(pairs)))
    rows = math.ceil(len(chosen) / cols)
    grid = np.zeros((rows * tile_size, cols * tile_size, 3), dtype=np.uint8)

    for idx, (img_path, lbl_path) in enumerate(chosen):
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        annotated = _draw_yolo_obb_on_image(img, lbl_path, taxonomy, title=img_path.name)
        tile = cv2.resize(annotated, (tile_size, tile_size), interpolation=cv2.INTER_AREA)
        r = idx // cols
        c = idx % cols
        grid[r * tile_size : (r + 1) * tile_size, c * tile_size : (c + 1) * tile_size] = tile

    output_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(output_path), grid, [int(cv2.IMWRITE_JPEG_QUALITY), 90])
    print(f"[QC] Saved Visual QC Grid ({len(chosen)} samples) -> {output_path}")
    return output_path


def main() -> int:
    parser = argparse.ArgumentParser(description="Create Visual QC Grid for assembled OBB dataset.")
    parser.add_argument("--processed-root", required=True, type=Path)
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml", type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--num-samples", type=int, default=24)
    parser.add_argument("--cols", type=int, default=4)
    parser.add_argument("--tile-size", type=int, default=480)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    taxonomy = Taxonomy.from_yaml(args.taxonomy)
    create_visual_qc_grid(
        processed_root=args.processed_root,
        taxonomy=taxonomy,
        output_path=args.output,
        num_samples=args.num_samples,
        cols=args.cols,
        tile_size=args.tile_size,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
