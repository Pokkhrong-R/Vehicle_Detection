# Drone Vehicle & Military Species Detection & Tracking (YOLO11-OBB)

Modular Python package + Thin Colab Notebooks (T4/L4) for detecting, tracking, and classifying civilian & military vehicle species from top-down / oblique RGB drone videos.

## Architecture Highlights
- **YOLO11-OBB (Day 1):** Oriented Bounding Boxes fit rotated vehicles cleanly and provide heading orientation.
- **2-Level Coarse-to-Fine Taxonomy (`configs/taxonomy.yaml`):**
  - **Coarse (6 classes for Detector):** `civilian_light`, `civilian_heavy`, `military_utility`, `armored_wheeled`, `armored_tracked`, `artillery_missile`.
  - **Fine-grained (16 functional species for Classifier):** `sedan`, `suv_van`, `pickup`, `truck_cargo`, `bus`, `heavy_construction`, `ltv_humvee`, `military_truck`, `fuel_logistics`, `apc_wheeled`, `ifv_wheeled`, `mrap`, `mbt_tank`, `ifv_apc_tracked`, `sph_artillery`, `mlrs_sam`.
- **Drone-Tuned Tracking (`configs/botsort_cmc.yaml`):** BoT-SORT with Visual Camera Motion Compensation (`sparseOptFlow`) to handle drone yaw/pitch/pan without requiring telemetry.
- **Interval Classifier + Temporal Voting:** Extracts upright rotated crops (`WarpAffine`), filters out small/motion-blurred crops, runs classification every *N* frames per Track ID, and aggregates votes via EMA so labels do not flicker.
- **Optional Telemetry Plugin (`src/vehicle_detection/telemetry/`):** RGB-only (`NoOpTelemetryProvider`) by default; ready to plug in MAVLink/KLV/CSV geo-projection later.

## Quick Start (Local)
```powershell
pip install -e ".[dev]"
pytest -v tests/
```

Run a smoke test on any video without GPU weights (mock backend):
```powershell
python -m vehicle_detection.cli track --source path/to/video.mp4 --detector-backend mock --classifier-backend mock --output-dir runs/smoke
```

## Google Colab Workflow (T4 16GB / L4 24GB)
1. Upload/clone this repository to Google Drive (`/content/drive/MyDrive/VehicleDetection`).
2. Open **`notebooks/colab_workbench.ipynb`** (All-in-One notebook with collapsible sections and automatic GPU memory cleanup between stages):
   - **Section 1:** Mount Drive, install package, and configure shared paths once.
   - **Section 2:** Map FAIR1M/DOTA/VEDAI/Military OBB labels into unified 6-class YOLO-OBB format and extract upright rotated crops for the 16-species classifier.
   - **Section 3:** Train `yolo11s-obb` (T4) or `yolo11m-obb` (L4) with drone RGB augmentations (`degrees=180`, `copy_paste=0.3`, `scale=0.6`).
   - **Section 4:** Train `convnext_tiny` on upright vehicle crops.
   - **Section 5:** Run tracking on drone videos and export Annotated MP4 + `frame_detections.jsonl` + `tracks_summary.csv`.

## Documentation & Progress
- **Daily Progress & Task Breakdown (Dec 2026):** [docs/logs/2026-12-daily-progress.md](docs/logs/2026-12-daily-progress.md)
- **Phase 1 Baseline Report (VEDAI + Mixkit Tracking):** [docs/reports/2026-12-08-vehicle-detection-baseline-report.md](docs/reports/2026-12-08-vehicle-detection-baseline-report.md)

## Storage & Hosting Strategy (Hybrid)
- **GitHub (Git):** Source code (`src/`), configs (`configs/`), Colab workbench (`notebooks/`), unit tests (`tests/`), and documentation (`docs/`).
- **Hugging Face Hub:** Large binary artifacts — trained weights (`best.pt`, `species_convnext_tiny.pt`), curated military vehicle datasets, and demo `.mp4` videos (excluded from Git via `.gitignore`).
