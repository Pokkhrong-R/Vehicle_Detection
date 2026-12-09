"""Assemble multi-source OBB datasets with pHash deduplication, train/val/test split, and Stage 2 manifest."""

from __future__ import annotations

import argparse
import json
import random
import shutil
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import yaml

from vehicle_detection.data.inspect_datasets import IMAGE_EXTS, _load_yolo_names
from vehicle_detection.data.map_datasets import (
    parse_dota_line,
    parse_fair1m_xml,
    parse_vedai_line,
    polygon_norm_to_obb_norm,
)
from vehicle_detection.taxonomy import Taxonomy


@dataclass
class ObjectAnnotation:
    coarse_id: int
    coarse_name: str
    fine_species: Optional[str]
    coords_norm: List[float]  # 8 floats [x1, y1, x2, y2, x3, y3, x4, y4]


@dataclass
class ImageRecord:
    source_name: str
    image_path: Path
    objects: List[ObjectAnnotation]
    phash_bits: Optional[np.ndarray] = None


@dataclass
class AssemblySummary:
    total_images_seen: int = 0
    duplicates_removed: int = 0
    empty_images_dropped: int = 0
    hbb_lines_rejected: int = 0
    kept_images: int = 0
    split_counts: Dict[str, int] = field(default_factory=dict)
    coarse_counts: Dict[str, int] = field(default_factory=dict)
    fine_counts: Dict[str, int] = field(default_factory=dict)
    source_image_counts: Dict[str, int] = field(default_factory=dict)


def compute_phash_bits(image_bgr: np.ndarray, hash_size: int = 8) -> np.ndarray:
    """Compute a 64-bit DCT perceptual hash (matches standard pHash, zero extra deps)."""
    gray = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2GRAY)
    resized = cv2.resize(
        gray, (hash_size * 4, hash_size * 4), interpolation=cv2.INTER_AREA
    ).astype(np.float32)
    dct = cv2.dct(resized)
    dct_low = dct[:hash_size, :hash_size]
    # Exclude DC component [0, 0] when computing median
    flat = dct_low.reshape(-1)
    med = float(np.median(flat[1:]))
    return (flat > med).astype(np.uint8)


def hamming_distance(bits_a: np.ndarray, bits_b: np.ndarray) -> int:
    return int(np.count_nonzero(bits_a != bits_b))


def deduplicate_records(
    records: List[ImageRecord],
    max_distance: int = 4,
) -> Tuple[List[ImageRecord], int]:
    """Remove near-duplicate images across all sources before splitting to prevent leakage."""
    kept: List[ImageRecord] = []
    kept_hashes: List[np.ndarray] = []
    duplicates = 0

    for rec in records:
        if rec.phash_bits is None:
            img = cv2.imread(str(rec.image_path))
            if img is None:
                continue
            rec.phash_bits = compute_phash_bits(img)

        is_dup = False
        for prev_hash in kept_hashes:
            if hamming_distance(rec.phash_bits, prev_hash) <= max_distance:
                is_dup = True
                break

        if is_dup:
            duplicates += 1
        else:
            kept.append(rec)
            kept_hashes.append(rec.phash_bits)

    return kept, duplicates


def _parse_source_directory(
    source_name: str,
    source_dir: Path,
    mapping_profile: str,
    taxonomy: Taxonomy,
    max_images: Optional[int] = None,
    seed: int = 42,
) -> Tuple[List[ImageRecord], int]:
    """Load and remap all OBB/Polygon/DOTA/VEDAI annotations from one source directory.

    When `max_images` is set and smaller than the dataset size, performs deterministic
    seeded random sampling (avoiding scene/order bias from taking only the first N files).
    """
    records: List[ImageRecord] = []
    hbb_rejected = 0
    if not source_dir.exists():
        print(f"[WARN] Source dir not found, skipping: {source_dir}")
        return records, hbb_rejected

    rng = random.Random(seed)

    # Check if VEDAI
    vedai_imgs = sorted(source_dir.rglob("*_co.png"))
    if vedai_imgs and mapping_profile == "vedai":
        if max_images is not None and len(vedai_imgs) > max_images:
            vedai_imgs = sorted(rng.sample(vedai_imgs, max_images))
        lbl_map = {p.stem: p for p in source_dir.rglob("*.txt") if p.stem.isdigit()}
        for img_path in vedai_imgs:
            stem = img_path.stem.replace("_co", "")
            lbl_path = lbl_map.get(stem)
            if lbl_path is None:
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                continue
            h, w = img.shape[:2]
            objs: List[ObjectAnnotation] = []
            for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                parsed = parse_vedai_line(line)
                if parsed is None:
                    continue
                coords, raw_label = parsed
                mapped = taxonomy.map_dataset_label(mapping_profile, raw_label)
                if mapped is None:
                    continue
                cid, cname, fine = mapped
                norm = [
                    min(1.0, max(0.0, val / float(w if idx % 2 == 0 else h)))
                    for idx, val in enumerate(coords)
                ]
                objs.append(ObjectAnnotation(cid, cname, fine, norm))
            records.append(ImageRecord(source_name, img_path, objs, compute_phash_bits(img)))
        return records, hbb_rejected

    # General YOLO-OBB / YOLO-Polygon / DOTA / FAIR1M XML layout
    id_to_name = _load_yolo_names(source_dir)
    all_images = sorted(
        p for p in source_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS
    )
    txt_by_stem: Dict[str, List[Path]] = {}
    for txt in source_dir.rglob("*.txt"):
        if txt.name.lower() in {"readme.txt", "classes.txt", "requirements.txt"}:
            continue
        txt_by_stem.setdefault(txt.stem, []).append(txt)

    if not txt_by_stem:
        xml_files = sorted(p for p in source_dir.rglob("*.xml") if p.is_file())
        if xml_files:
            img_by_name = {p.name: p for p in all_images}
            img_by_stem = {p.stem: p for p in all_images}
            paired_xmls: List[Tuple[Path, Path, List[Tuple[List[float], str]]]] = []
            for xp in xml_files:
                fname, _, raw_objs = parse_fair1m_xml(xp)
                img_path = img_by_name.get(fname) if fname else None
                if img_path is None:
                    img_path = img_by_stem.get(xp.stem)
                if img_path is not None:
                    paired_xmls.append((img_path, xp, raw_objs))

            if max_images is not None and len(paired_xmls) > max_images:
                print(
                    f"[CAP] {source_name}: sampling {max_images}/{len(paired_xmls)} images (seed={seed})"
                )
                paired_xmls = sorted(rng.sample(paired_xmls, max_images), key=lambda t: str(t[0]))

            for img_path, _, raw_objs in paired_xmls:
                img = cv2.imread(str(img_path))
                if img is None:
                    continue
                h, w = img.shape[:2]
                objs = []
                for coords, raw_label in raw_objs:
                    mapped = taxonomy.map_dataset_label(mapping_profile, raw_label)
                    if mapped is None:
                        continue
                    cid, cname, fine = mapped
                    norm = [
                        min(1.0, max(0.0, val / float(w if idx % 2 == 0 else h)))
                        for idx, val in enumerate(coords)
                    ]
                    objs.append(ObjectAnnotation(cid, cname, fine, norm))
                records.append(ImageRecord(source_name, img_path, objs, compute_phash_bits(img)))
            return records, hbb_rejected

    # Keep only images that have a matching annotation file before seeded random capping
    labeled_images = [p for p in all_images if p.stem in txt_by_stem]
    if max_images is not None and len(labeled_images) > max_images:
        print(
            f"[CAP] {source_name}: sampling {max_images}/{len(labeled_images)} images (seed={seed})"
        )
        labeled_images = sorted(rng.sample(labeled_images, max_images))

    for img_path in labeled_images:
        candidates = txt_by_stem[img_path.stem]
        # Prefer label file in matching sibling 'labels' directory
        lbl_path = candidates[0]
        for cand in candidates:
            if cand.parent.parent == img_path.parent.parent:
                lbl_path = cand
                break

        img = cv2.imread(str(img_path))
        if img is None:
            continue
        h, w = img.shape[:2]
        objs = []

        for line in lbl_path.read_text(encoding="utf-8", errors="ignore").splitlines():
            stripped = line.strip()
            if not stripped or stripped.startswith("imagesource:") or stripped.startswith("gsd:"):
                continue
            parts = stripped.split()
            # Try DOTA first (8 floats + class name)
            dota_parsed = parse_dota_line(stripped)
            if dota_parsed is not None and not parts[8].replace(".", "", 1).isdigit():
                coords, raw_label = dota_parsed
                mapped = taxonomy.map_dataset_label(mapping_profile, raw_label)
                if mapped is None:
                    continue
                cid, cname, fine = mapped
                norm = [
                    min(1.0, max(0.0, val / float(w if idx % 2 == 0 else h)))
                    for idx, val in enumerate(coords)
                ]
                objs.append(ObjectAnnotation(cid, cname, fine, norm))
                continue

            # Reject 5-column HBB strictly
            if len(parts) == 5:
                hbb_rejected += 1
                continue

            # YOLO-OBB (9 cols) or YOLO-Polygon (>9 odd cols)
            if len(parts) >= 9 and (len(parts) - 1) % 2 == 0:
                try:
                    src_id = int(float(parts[0]))
                    raw_coords = [float(v) for v in parts[1:]]
                except ValueError:
                    continue
                src_name = id_to_name.get(src_id, str(src_id))
                mapped = taxonomy.map_dataset_label(mapping_profile, src_name)
                if mapped is None:
                    continue
                cid, cname, fine = mapped
                if len(raw_coords) == 8:
                    norm = [min(1.0, max(0.0, v)) for v in raw_coords]
                else:
                    norm = polygon_norm_to_obb_norm(raw_coords, w, h)
                objs.append(ObjectAnnotation(cid, cname, fine, norm))

        records.append(ImageRecord(source_name, img_path, objs, compute_phash_bits(img)))

    return records, hbb_rejected


def assemble_obb_dataset(
    sources: List[Dict[str, Any]],
    raw_root: Path,
    converted_root: Path,
    processed_root: Path,
    taxonomy: Taxonomy,
    train_ratio: float = 0.80,
    val_ratio: float = 0.15,
    test_ratio: float = 0.05,
    seed: int = 42,
    phash_max_distance: int = 4,
    keep_empty_images: bool = False,
    imbalance_warn_ratio: float = 0.05,
) -> AssemblySummary:
    """Merge all sources, deduplicate via pHash, split train/val/test, and export YOLO-OBB + manifest."""
    summary = AssemblySummary()
    all_records: List[ImageRecord] = []

    for src in sources:
        if not src.get("enabled", True):
            continue
        name = str(src["name"])
        profile = str(src.get("mapping_profile", "military_generic"))
        max_imgs = src.get("max_images")

        # Prefer SAM-converted directory if it exists
        src_dir = converted_root / name
        if not src_dir.exists():
            src_dir = raw_root / name

        recs, hbb_rej = _parse_source_directory(
            source_name=name,
            source_dir=src_dir,
            mapping_profile=profile,
            taxonomy=taxonomy,
            max_images=int(max_imgs) if max_imgs is not None else None,
            seed=seed,
        )
        summary.hbb_lines_rejected += hbb_rej
        all_records.extend(recs)

    summary.total_images_seen = len(all_records)

    if not keep_empty_images:
        non_empty = [r for r in all_records if len(r.objects) > 0]
        summary.empty_images_dropped = len(all_records) - len(non_empty)
        all_records = non_empty

    deduped, dup_cnt = deduplicate_records(all_records, max_distance=phash_max_distance)
    summary.duplicates_removed = dup_cnt
    summary.kept_images = len(deduped)

    # Deterministic shuffle & train/val/test split
    rng = random.Random(seed)
    rng.shuffle(deduped)
    n = len(deduped)
    n_train = int(round(n * train_ratio))
    n_val = int(round(n * val_ratio))
    if n >= 3:
        n_train = max(1, min(n - 2, n_train))
        n_val = max(1, min(n - n_train - 1, n_val))

    splits = {
        "train": deduped[:n_train],
        "val": deduped[n_train : n_train + n_val],
        "test": deduped[n_train + n_val :],
    }

    if processed_root.exists():
        shutil.rmtree(processed_root)
    for sp in ("train", "val", "test"):
        (processed_root / "images" / sp).mkdir(parents=True, exist_ok=True)
        (processed_root / "labels" / sp).mkdir(parents=True, exist_ok=True)

    coarse_counter: Counter[str] = Counter()
    fine_counter: Counter[str] = Counter()
    source_counter: Counter[str] = Counter()
    manifest_lines: List[str] = []

    for sp, recs in splits.items():
        summary.split_counts[sp] = len(recs)
        for idx, rec in enumerate(recs):
            ext = rec.image_path.suffix.lower()
            out_stem = f"{rec.source_name}_{idx:06d}_{rec.image_path.stem}"
            dst_img = processed_root / "images" / sp / f"{out_stem}{ext}"
            dst_lbl = processed_root / "labels" / sp / f"{out_stem}.txt"

            shutil.copy2(rec.image_path, dst_img)
            source_counter[rec.source_name] += 1

            yolo_lines: List[str] = []
            for obj in rec.objects:
                coords_str = " ".join(f"{v:.6f}" for v in obj.coords_norm)
                yolo_lines.append(f"{obj.coarse_id} {coords_str}")
                coarse_counter[obj.coarse_name] += 1
                if obj.fine_species:
                    fine_counter[obj.fine_species] += 1
                manifest_lines.append(
                    json.dumps(
                        {
                            "split": sp,
                            "source": rec.source_name,
                            "image_rel": f"images/{sp}/{out_stem}{ext}",
                            "coarse_id": obj.coarse_id,
                            "coarse_name": obj.coarse_name,
                            "fine_species": obj.fine_species,
                            "coords_norm": obj.coords_norm,
                        }
                    )
                )

            dst_lbl.write_text(
                "\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8"
            )

    summary.coarse_counts = dict(sorted(coarse_counter.items()))
    summary.fine_counts = dict(sorted(fine_counter.items()))
    summary.source_image_counts = dict(sorted(source_counter.items()))

    # Write Ultralytics dataset.yaml
    names = {cid: taxonomy.coarse_name(cid) for cid in sorted(taxonomy.coarse_classes.keys())}
    dataset_yaml = {
        "path": str(processed_root.as_posix()),
        "train": "images/train",
        "val": "images/val",
        "test": "images/test",
        "names": names,
    }
    with open(processed_root / "dataset.yaml", "w", encoding="utf-8") as f:
        yaml.safe_dump(dataset_yaml, f, sort_keys=False)

    # Write Stage 2 fine-grained manifest
    (processed_root / "fine_labels_manifest.jsonl").write_text(
        "\n".join(manifest_lines) + ("\n" if manifest_lines else ""), encoding="utf-8"
    )

    _print_assembly_report(summary, taxonomy, imbalance_warn_ratio)
    return summary


def _print_assembly_report(
    summary: AssemblySummary, taxonomy: Taxonomy, imbalance_warn_ratio: float
) -> None:
    print("\n" + "=" * 86)
    print("ASSEMBLED YOLO11-OBB DATASET SUMMARY")
    print("=" * 86)
    print(
        f"Images seen={summary.total_images_seen} | Empty dropped={summary.empty_images_dropped} "
        f"| pHash duplicates removed={summary.duplicates_removed} | Kept={summary.kept_images}"
    )
    print(f"Splits: {summary.split_counts} | By source: {summary.source_image_counts}")
    if summary.hbb_lines_rejected > 0:
        print(f"[WARN] Rejected {summary.hbb_lines_rejected} raw 5-col HBB lines during assembly.")

    print("\nCoarse Class Distribution (Stage 1 YOLO11-OBB):")
    total_objs = sum(summary.coarse_counts.values())
    mean_cnt = total_objs / max(1, taxonomy.num_coarse)
    for cid in sorted(taxonomy.coarse_classes.keys()):
        cname = taxonomy.coarse_name(cid)
        cnt = summary.coarse_counts.get(cname, 0)
        pct = (100.0 * cnt / total_objs) if total_objs else 0.0
        flag = "  <-- [IMBALANCE WARN]" if total_objs > 0 and cnt < mean_cnt * imbalance_warn_ratio else ""
        print(f"  {cid}: {cname:<22} {cnt:>7d} ({pct:5.1f}%){flag}")

    if summary.fine_counts:
        print("\nFine Species Distribution (for Stage 2 ConvNeXt-Tiny):")
        for sp, cnt in summary.fine_counts.items():
            print(f"  - {sp:<22} {cnt:>7d}")
    print("=" * 86 + "\n")


def main() -> int:
    parser = argparse.ArgumentParser(description="Assemble unified multi-source YOLO11-OBB dataset.")
    parser.add_argument("--datasets-config", default="configs/datasets.yaml", type=Path)
    parser.add_argument("--taxonomy", default="configs/taxonomy.yaml", type=Path)
    parser.add_argument("--raw-root", default=None, type=Path)
    parser.add_argument("--converted-root", default=None, type=Path)
    parser.add_argument("--processed-root", default=None, type=Path)
    args = parser.parse_args()

    with open(args.datasets_config, "r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    taxonomy = Taxonomy.from_yaml(args.taxonomy)
    ws = cfg["workspace"]
    asm = cfg.get("assembly", {})

    assemble_obb_dataset(
        sources=cfg.get("sources", []),
        raw_root=args.raw_root or Path(ws["raw_root"]),
        converted_root=args.converted_root or Path(ws["converted_root"]),
        processed_root=args.processed_root or Path(ws["processed_root"]),
        taxonomy=taxonomy,
        train_ratio=float(asm.get("train_ratio", 0.80)),
        val_ratio=float(asm.get("val_ratio", 0.15)),
        test_ratio=float(asm.get("test_ratio", 0.05)),
        seed=int(asm.get("seed", 42)),
        phash_max_distance=int(asm.get("phash_max_distance", 4)),
        keep_empty_images=bool(asm.get("keep_empty_images", False)),
        imbalance_warn_ratio=float(asm.get("imbalance_warn_ratio", 0.05)),
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
