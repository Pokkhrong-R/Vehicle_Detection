from pathlib import Path

import cv2
import numpy as np

from vehicle_detection.data.assemble_obb_dataset import (
    ImageRecord,
    ObjectAnnotation,
    assemble_obb_dataset,
    compute_phash_bits,
    deduplicate_records,
)
from vehicle_detection.data.convert_hbb2obb import (
    _split_hbb_and_direct_obb_lines,
    run_hbb2obb_on_dataset,
    validate_and_filter_obb_file,
)
from vehicle_detection.data.extract_rotated_crops import extract_crops_from_manifest
from vehicle_detection.data.inspect_datasets import inspect_single_dataset
from vehicle_detection.data.visual_qc import create_visual_qc_grid
from vehicle_detection.taxonomy import Taxonomy

TAXONOMY_PATH = Path(__file__).resolve().parents[1] / "configs" / "taxonomy.yaml"


def _make_textured_image(path: Path, seed: int, size: int = 256) -> None:
    rng = np.random.default_rng(seed)
    # Build distinct low-frequency spatial pattern + high-frequency texture so each seed is visually unique
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    freq_x = 1.0 + (seed % 5) * 0.7
    freq_y = 1.0 + ((seed // 5) % 5) * 0.7
    phase = float(seed) * 1.13
    wave = 127.5 + 85.0 * np.sin(2 * np.pi * freq_x * xx / size + phase) * np.cos(
        2 * np.pi * freq_y * yy / size - phase
    )
    noise = rng.integers(-25, 25, size=(size, size, 3), dtype=np.int16)
    img = np.clip(wave[:, :, None] + noise, 0, 255).astype(np.uint8)
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def test_inspect_detects_hbb_vs_obb_vs_dota(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)

    # 1) 5-col HBB Roboflow-style dataset
    hbb_dir = tmp_path / "rf_hbb"
    _make_textured_image(hbb_dir / "train" / "images" / "a.jpg", seed=1)
    (hbb_dir / "train" / "labels").mkdir(parents=True, exist_ok=True)
    (hbb_dir / "train" / "labels" / "a.txt").write_text("0 0.5 0.5 0.2 0.1\n1 0.2 0.2 0.1 0.1\n", encoding="utf-8")
    (hbb_dir / "data.yaml").write_text("names: ['tank', 'trench']\n", encoding="utf-8")

    r_hbb = inspect_single_dataset("rf_hbb", hbb_dir, "mv_detection_fecl", tax)
    assert r_hbb.detected_format == "yolo_hbb_5col"
    assert r_hbb.needs_hbb2obb is True
    assert r_hbb.mapped_coarse_counts == {"armored_vehicle": 1}
    assert r_hbb.unmapped_classes == {"trench": 1}

    # 2) 9-col OBB dataset
    obb_dir = tmp_path / "rf_obb"
    _make_textured_image(obb_dir / "train" / "images" / "b.jpg", seed=2)
    (obb_dir / "train" / "labels").mkdir(parents=True, exist_ok=True)
    (obb_dir / "train" / "labels" / "b.txt").write_text(
        "0 0.2 0.2 0.4 0.25 0.35 0.45 0.15 0.4\n", encoding="utf-8"
    )
    (obb_dir / "data.yaml").write_text("names: ['panzer']\n", encoding="utf-8")

    r_obb = inspect_single_dataset("rf_obb", obb_dir, "mil_det", tax)
    assert r_obb.detected_format == "yolo_obb_9col"
    assert r_obb.needs_hbb2obb is False

    # 3) DOTA dataset
    dota_dir = tmp_path / "fair1m_mini"
    _make_textured_image(dota_dir / "images" / "c.png", seed=3)
    (dota_dir / "labels").mkdir(parents=True, exist_ok=True)
    (dota_dir / "labels" / "c.txt").write_text(
        "40 40 120 40 120 90 40 90 Excavator 0\n", encoding="utf-8"
    )
    r_dota = inspect_single_dataset("fair1m_mini", dota_dir, "fair1m", tax)
    assert r_dota.detected_format == "dota_poly"
    assert r_dota.needs_hbb2obb is False
    assert r_dota.mapped_coarse_counts == {"heavy_construction": 1}


def test_hbb2obb_filter_drops_small_0deg_fallback_and_bad_area(tmp_path: Path):
    hbb_lbl = tmp_path / "in_hbb.txt"
    obb_lbl = tmp_path / "raw_obb.txt"
    out_lbl = tmp_path / "clean_obb.txt"

    # Image 1000 x 1000:
    # Box 0: valid rotated OBB (~60x40 px) inside HBB (~80x80 px -> area ratio ~0.375)
    # Box 1: tiny box (~10x10 px -> < 20px min_side) -> must drop
    # Box 2: exact 0-degree HBB fallback -> must drop
    # Box 3: collapsed mask (area ratio < 0.15) -> must drop
    hbb_lbl.write_text(
        "0 0.50 0.50 0.08 0.08\n"
        "0 0.20 0.20 0.02 0.02\n"
        "0 0.70 0.70 0.10 0.10\n"
        "0 0.30 0.70 0.20 0.20\n",
        encoding="utf-8",
    )
    obb_lbl.write_text(
        "0 0.47 0.49 0.52 0.46 0.54 0.50 0.49 0.53\n"
        "0 0.195 0.195 0.205 0.195 0.205 0.205 0.195 0.205\n"
        "0 0.65 0.65 0.75 0.65 0.75 0.75 0.65 0.75\n"
        "0 0.29 0.69 0.315 0.69 0.315 0.715 0.29 0.715\n",
        encoding="utf-8",
    )

    stats = validate_and_filter_obb_file(
        obb_label_path=obb_lbl,
        hbb_label_path=hbb_lbl,
        image_size=(1000, 1000),
        output_label_path=out_lbl,
        min_side_px=20.0,
        min_area_ratio=0.15,
        max_area_ratio=1.35,
        reject_axis_aligned_fallback=True,
    )
    assert stats.boxes_kept == 1
    assert stats.small_boxes_dropped == 1
    assert stats.axis_fallback_dropped == 1
    assert stats.area_ratio_dropped == 1
    kept = out_lbl.read_text(encoding="utf-8").strip().splitlines()
    assert len(kept) == 1
    assert len(kept[0].split()) == 9


def test_phash_deduplication_removes_near_duplicates(tmp_path: Path):
    p1 = tmp_path / "img1.jpg"
    p2 = tmp_path / "img1_recompressed.jpg"
    p3 = tmp_path / "img2_distinct.jpg"
    _make_textured_image(p1, seed=10)
    # Re-encode p1 at lower JPEG quality (simulates cross-dataset duplicate)
    img1 = cv2.imread(str(p1))
    cv2.imwrite(str(p2), img1, [int(cv2.IMWRITE_JPEG_QUALITY), 60])
    _make_textured_image(p3, seed=99)

    dummy_obj = [ObjectAnnotation(3, "armored_vehicle", "mbt_tank", [0.1, 0.1, 0.2, 0.1, 0.2, 0.2, 0.1, 0.2])]
    records = [
        ImageRecord("src_a", p1, dummy_obj, compute_phash_bits(img1)),
        ImageRecord("src_b", p2, dummy_obj, compute_phash_bits(cv2.imread(str(p2)))),
        ImageRecord("src_b", p3, dummy_obj, compute_phash_bits(cv2.imread(str(p3)))),
    ]
    deduped, removed = deduplicate_records(records, max_distance=4)
    assert removed == 1
    assert len(deduped) == 2


def test_assemble_visual_qc_and_stage2_crop_handoff(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    raw_root = tmp_path / "raw"
    conv_root = tmp_path / "converted"
    proc_root = tmp_path / "processed"
    crops_root = tmp_path / "crops"

    # Source 1 (FAIR1M DOTA): 4 distinct images with Excavator -> heavy_construction
    s1 = raw_root / "fair1m"
    for i in range(4):
        _make_textured_image(s1 / "images" / f"f{i}.png", seed=100 + i)
        (s1 / "labels").mkdir(parents=True, exist_ok=True)
        (s1 / "labels" / f"f{i}.txt").write_text(
            "60 60 140 60 140 120 60 120 Excavator 0\n", encoding="utf-8"
        )

    # Source 2 (Converted Roboflow OBB): 4 distinct images with Tank + AFV
    s2 = conv_root / "mv_detection_fecl"
    s2.mkdir(parents=True, exist_ok=True)
    (s2 / "data.yaml").write_text("names: ['tank', 'apc/ifv']\n", encoding="utf-8")
    for i in range(4):
        _make_textured_image(s2 / "train" / "images" / f"m{i}.jpg", seed=200 + i)
        (s2 / "train" / "labels").mkdir(parents=True, exist_ok=True)
        (s2 / "train" / "labels" / f"m{i}.txt").write_text(
            "0 0.20 0.20 0.50 0.25 0.45 0.55 0.15 0.50\n"
            "1 0.60 0.60 0.85 0.62 0.82 0.88 0.58 0.85\n",
            encoding="utf-8",
        )

    sources = [
        {"name": "fair1m", "enabled": True, "mapping_profile": "fair1m"},
        {"name": "mv_detection_fecl", "enabled": True, "mapping_profile": "mv_detection_fecl"},
    ]
    summary = assemble_obb_dataset(
        sources=sources,
        raw_root=raw_root,
        converted_root=conv_root,
        processed_root=proc_root,
        taxonomy=tax,
    )
    assert summary.kept_images == 8
    assert summary.coarse_counts == {"armored_vehicle": 8, "heavy_construction": 4}
    assert summary.fine_counts == {"heavy_construction": 4, "mbt_tank": 4}
    assert (proc_root / "dataset.yaml").exists()
    assert (proc_root / "fine_labels_manifest.jsonl").exists()

    # Visual QC grid
    qc_out = proc_root / "visual_qc_grid.jpg"
    create_visual_qc_grid(proc_root, tax, qc_out, num_samples=6, cols=3, tile_size=240)
    assert qc_out.exists()

    # Stage 2 handoff via manifest (preserves split & fine_species)
    saved, _ = extract_crops_from_manifest(
        processed_root=proc_root,
        manifest_path=proc_root / "fine_labels_manifest.jsonl",
        output_dir=crops_root,
        min_crop_px=16,
        min_sharpness=1.0,
    )
    assert saved == 8  # 4 heavy_construction + 4 mbt_tank (4 apc/ifv had fine=None -> skipped)
    all_crop_files = list(crops_root.rglob("*.jpg"))
    assert len(all_crop_files) == 8
    species_dirs = {p.parent.name for p in all_crop_files}
    assert species_dirs == {"heavy_construction", "mbt_tank"}


def test_hbb2obb_keeps_genuine_0deg_vehicle_and_handles_missing_labels(tmp_path: Path):
    img_path = tmp_path / "scene.png"
    _make_textured_image(img_path, seed=55, size=500)
    img = cv2.imread(str(img_path))

    hbb_lbl = tmp_path / "in_hbb.txt"
    obb_lbl = tmp_path / "raw_obb.txt"

    # Box 0: genuine 0-degree vehicle (SAM mask is tighter than HBB -> MUST BE KEPT!)
    # Box 1: exact HBB rectangle fallback -> MUST BE DROPPED
    # Box 2: tiny box (<20px) -> MUST BE DROPPED
    hbb_lbl.write_text(
        "0 0.50 0.50 0.20 0.12\n"
        "0 0.20 0.20 0.10 0.10\n"
        "0 0.80 0.80 0.02 0.02\n",
        encoding="utf-8",
    )
    obb_lbl.write_text(
        "0 0.41 0.45 0.59 0.45 0.59 0.55 0.41 0.55\n"  # 0-deg axis-aligned, tighter than HBB
        "0 0.15 0.15 0.25 0.15 0.25 0.25 0.15 0.25\n"  # exact HBB fallback
        "0 0.79 0.79 0.81 0.79 0.81 0.81 0.79 0.81\n", # 10x10 px < 20px
        encoding="utf-8",
    )

    # Mode 1: mask_objects -> keeps genuine 0-deg box & masks dropped boxes on output image
    out_lbl_mask = tmp_path / "out_mask.txt"
    out_img_mask = tmp_path / "out_mask.png"
    st_mask = validate_and_filter_obb_file(
        obb_label_path=obb_lbl,
        hbb_label_path=hbb_lbl,
        image_size=(500, 500),
        output_label_path=out_lbl_mask,
        min_side_px=20.0,
        reject_axis_aligned_fallback=True,
        image_bgr=img,
        output_image_path=out_img_mask,
        on_dropped_boxes="mask_objects",
        warn_dropped_per_image=2,
    )
    assert st_mask.boxes_kept == 1
    assert st_mask.axis_fallback_dropped == 1
    assert st_mask.small_boxes_dropped == 1
    assert st_mask.images_warned_missing_label == 1
    assert st_mask.images_masked_missing_label == 1
    assert out_img_mask.exists()

    # Verify dropped region (box 1: x=75..125, y=75..125) was painted flat (per-channel spatial std == 0)
    masked_loaded = cv2.imread(str(out_img_mask))
    assert float(np.std(masked_loaded[80:120, 80:120], axis=(0, 1)).max()) == 0.0

    # Mode 2: drop_image -> drops entire image when >= 2 boxes are dropped
    out_lbl_drop = tmp_path / "out_drop.txt"
    st_drop = validate_and_filter_obb_file(
        obb_label_path=obb_lbl,
        hbb_label_path=hbb_lbl,
        image_size=(500, 500),
        output_label_path=out_lbl_drop,
        min_side_px=20.0,
        reject_axis_aligned_fallback=True,
        on_dropped_boxes="drop_image",
        warn_dropped_per_image=2,
    )
    assert st_drop.images_dropped_missing_label == 1
    assert st_drop.boxes_kept == 0
    assert not out_lbl_drop.exists()


def test_assemble_respects_seeded_max_images_cap(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    raw_root = tmp_path / "raw"
    conv_root = tmp_path / "converted"
    proc_a = tmp_path / "proc_a"
    proc_b = tmp_path / "proc_b"

    src_dir = raw_root / "aerial_vehicle_obb"
    src_dir.mkdir(parents=True, exist_ok=True)
    (src_dir / "data.yaml").write_text("names: ['car']\n", encoding="utf-8")
    for i in range(10):
        _make_textured_image(src_dir / "images" / f"img_{i:02d}.jpg", seed=300 + i * 7)
        (src_dir / "labels").mkdir(parents=True, exist_ok=True)
        (src_dir / "labels" / f"img_{i:02d}.txt").write_text(
            "0 0.2 0.2 0.4 0.2 0.4 0.4 0.2 0.4\n", encoding="utf-8"
        )

    sources = [
        {
            "name": "aerial_vehicle_obb",
            "enabled": True,
            "mapping_profile": "aerial_vehicle_obb",
            "max_images": 4,
        }
    ]
    sum_a = assemble_obb_dataset(sources, raw_root, conv_root, proc_a, tax, seed=42)
    sum_b = assemble_obb_dataset(sources, raw_root, conv_root, proc_b, tax, seed=42)

    assert sum_a.kept_images == 4
    assert sum_b.kept_images == 4
    stems_a = sorted(p.name for p in (proc_a / "images").rglob("*.jpg"))
    stems_b = sorted(p.name for p in (proc_b / "images").rglob("*.jpg"))
    assert stems_a == stems_b


def test_fair1m_xml_5point_inspect_and_assemble(tmp_path: Path):
    tax = Taxonomy.from_yaml(TAXONOMY_PATH)
    raw_root = tmp_path / "raw"
    conv_root = tmp_path / "converted"
    proc_root = tmp_path / "processed"
    fair_dir = raw_root / "fair1m" / "data"
    _make_textured_image(fair_dir / "images" / "0.tif", seed=77, size=200)
    (fair_dir / "labelXmls").mkdir(parents=True, exist_ok=True)
    # 5-point closed polygon where point 5 repeats point 1
    (fair_dir / "labelXmls" / "0.xml").write_text(
        """<?xml version="1.0" encoding="utf-8"?>
<annotation>
  <source><filename>0.tif</filename></source>
  <size><width>200</width><height>200</height><depth>3</depth></size>
  <objects>
    <object>
      <possibleresult><name>Cargo Truck</name></possibleresult>
      <points>
        <point>40.0,40.0</point>
        <point>120.0,40.0</point>
        <point>120.0,80.0</point>
        <point>40.0,80.0</point>
        <point>40.0,40.0</point>
      </points>
    </object>
    <object>
      <possibleresult><name>Liquid Cargo Ship</name></possibleresult>
      <points>
        <point>10.0,10.0</point>
        <point>30.0,10.0</point>
        <point>30.0,20.0</point>
        <point>10.0,20.0</point>
        <point>10.0,10.0</point>
      </points>
    </object>
  </objects>
</annotation>
""",
        encoding="utf-8",
    )

    rep = inspect_single_dataset("fair1m", raw_root / "fair1m", "fair1m", tax)
    assert rep.detected_format == "fair1m_xml"
    assert rep.needs_hbb2obb is False
    assert rep.mapped_coarse_counts == {"civilian_heavy": 1}
    assert rep.unmapped_classes == {"Liquid Cargo Ship": 1}

    summary = assemble_obb_dataset(
        [{"name": "fair1m", "enabled": True, "mapping_profile": "fair1m"}],
        raw_root,
        conv_root,
        proc_root,
        tax,
    )
    assert summary.kept_images == 1
    assert summary.coarse_counts == {"civilian_heavy": 1}
    lbl_lines = list((proc_root / "labels").rglob("*.txt"))[0].read_text(encoding="utf-8").strip().splitlines()
    assert len(lbl_lines) == 1
    assert len(lbl_lines[0].split()) == 9


def test_convert_hbb2obb_polygon_and_checkpoint_resume(tmp_path: Path, monkeypatch):
    import shutil
    import subprocess

    raw_dir = tmp_path / "raw_mil"
    conv_dir = tmp_path / "conv_mil"
    ckpt_dir = tmp_path / "drive_ckpt"

    # Mixed image 0: 1 HBB line + 1 6-vertex yolo_polygon line
    # Poly-only image 1: 1 5-vertex yolo_polygon line (must convert directly without SAM)
    _make_textured_image(raw_dir / "train" / "images" / "img0.jpg", seed=11, size=400)
    _make_textured_image(raw_dir / "train" / "images" / "img1.jpg", seed=12, size=400)
    (raw_dir / "train" / "labels").mkdir(parents=True, exist_ok=True)
    (raw_dir / "data.yaml").write_text("names: ['panzer']\n", encoding="utf-8")

    (raw_dir / "train" / "labels" / "img0.txt").write_text(
        "0 0.50 0.50 0.20 0.20\n"
        "0 0.10 0.10 0.20 0.10 0.25 0.15 0.20 0.20 0.10 0.20 0.08 0.15\n",
        encoding="utf-8",
    )
    (raw_dir / "train" / "labels" / "img1.txt").write_text(
        "0 0.30 0.30 0.45 0.30 0.48 0.40 0.40 0.45 0.30 0.40\n",
        encoding="utf-8",
    )

    hbb_l, direct_l = _split_hbb_and_direct_obb_lines(raw_dir / "train" / "labels" / "img0.txt", 400, 400)
    assert len(hbb_l) == 1
    assert len(direct_l) == 1 and len(direct_l[0].split()) == 9

    sam_calls = []

    def fake_run(cmd, check=True):
        sam_calls.append(cmd)
        assert "--normalize" in cmd
        assert "--sam_models" in cmd
        lbl_dir = Path(cmd[cmd.index("--hbb_dir") + 1])
        out_dir = Path(cmd[cmd.index("--obb_dir") + 1])
        out_dir.mkdir(parents=True, exist_ok=True)
        for txt in lbl_dir.glob("*.txt"):
            # Write rotated OBB for each HBB input
            (out_dir / txt.name).write_text("0 0.42 0.44 0.58 0.41 0.60 0.56 0.44 0.59\n", encoding="utf-8")

    monkeypatch.setattr(shutil, "which", lambda name: "/usr/bin/hbb2obb")
    monkeypatch.setattr(subprocess, "run", fake_run)

    st1 = run_hbb2obb_on_dataset(
        source_name="mil_det",
        raw_dataset_dir=raw_dir,
        converted_dataset_dir=conv_dir,
        chunk_size=1,
        checkpoint_dir=ckpt_dir,
    )
    assert len(sam_calls) == 1  # SAM invoked ONLY for img0, NOT poly-only img1
    assert st1.polygon_boxes_converted == 2
    assert len((conv_dir / "train" / "labels" / "img0.txt").read_text(encoding="utf-8").strip().splitlines()) == 2
    assert len((conv_dir / "train" / "labels" / "img1.txt").read_text(encoding="utf-8").strip().splitlines()) == 1
    assert len(list((ckpt_dir / "mil_det").glob("*.tar"))) == 2

    # Simulate Colab VM wipe & resume from Drive checkpoint
    shutil.rmtree(conv_dir)
    sam_calls.clear()
    st2 = run_hbb2obb_on_dataset(
        source_name="mil_det",
        raw_dataset_dir=raw_dir,
        converted_dataset_dir=conv_dir,
        chunk_size=1,
        checkpoint_dir=ckpt_dir,
    )
    assert st2.files_resumed == 2
    assert len(sam_calls) == 0
    assert (conv_dir / "train" / "images" / "img0.jpg").exists()
    assert (conv_dir / "train" / "images" / "img1.jpg").exists()


