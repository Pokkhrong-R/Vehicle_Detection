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

## Inference-Only (No Training) — Phase 3 Weights
Phase 3 weights and `val`/`test` evaluation artifacts (confusion matrices + training curves) are published in the **private** Hugging Face repo [`Pokzy/vehicle-detection-phase3-weights`](https://huggingface.co/Pokzy/vehicle-detection-phase3-weights). You need an HF token with access to that private repo — authenticate once with `hf auth login` or set `HF_TOKEN` in the environment.

| Stage | File in the private repo |
| :--- | :--- |
| Stage 1 YOLO11-OBB | `obb/coarse_6cls_v3/best.pt` |
| Stage 2 ConvNeXt-Tiny | `classifier/species_convnext_tiny_v3.pt` |
| Evaluation artifacts | `obb/coarse_6cls_v3/{eval_val,eval_test}/`, `classifier/eval_{val,test}/` |

### CLI (download weights, then run `vehicle-track`)
```powershell
pip install -e ".[ml]"
hf auth login   # once; or: $env:HF_TOKEN = "hf_..."

$det = python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Pokzy/vehicle-detection-phase3-weights', 'obb/coarse_6cls_v3/best.pt'))"
$clf = python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Pokzy/vehicle-detection-phase3-weights', 'classifier/species_convnext_tiny_v3.pt'))"

vehicle-track track --source path/to/video.mp4 --config configs/pipeline.yaml `
  --weights $det --classifier-backend timm --classifier-weights $clf `
  --output-dir runs/inference
```

`configs/pipeline.yaml` is used as-is (`detector.conf=0.35`, `detector.imgsz=1024`, `classifier.interval_frames=5`, `voting.restrict_to_coarse=true`, `output.min_track_frames=3`). Outputs are the tracked MP4 plus `*_tracks_summary.csv` and `*_frame_detections.jsonl`.

### Colab (inference-only)
```python
# Run from the repository root; HF_TOKEN must be set as a Colab secret / env var.
!pip -q install -e ".[ml]"

from huggingface_hub import hf_hub_download

DET = hf_hub_download("Pokzy/vehicle-detection-phase3-weights", "obb/coarse_6cls_v3/best.pt")
CLF = hf_hub_download("Pokzy/vehicle-detection-phase3-weights", "classifier/species_convnext_tiny_v3.pt")

!vehicle-track track --source /content/video.mp4 --config configs/pipeline.yaml \
  --weights {DET} --classifier-backend timm --classifier-weights {CLF} \
  --output-dir /content/inference_out
```

### Local Web UI (RTX 3050 6GB friendly)
```powershell
pip install -e ".[ml,ui]"
vehicle-ui --port 7860
```
Open `http://127.0.0.1:7860`, upload a clip, and run the 2-stage pipeline. Local weights are pre-filled with the Phase 3 checkpoints (`coarse_6cls_v3/weights/best.pt` + `species_convnext_tiny_v3.pt`) when present; the **Download Weights from Private HF Hub** accordion defaults to `Pokzy/vehicle-detection-phase3-weights` and can download the weights using `HF_TOKEN`. Outputs are written under `runs/gradio_ui/` (tracked MP4 in H.264, CSV summary, and JSONL detections).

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

## References, Datasets & Copyrights

> **Notice:** This repository contains source code, configuration files, and evaluation summaries only. External datasets and stock videos are **not** redistributed here and remain the property of their respective copyright holders.

### 1. VEDAI (Vehicle Detection in Aerial Imagery) — *Used in Phase 1 Baseline*
- **Source:** https://downloads.greyc.fr/vedai/
- **Copyright & Ownership:** © Sébastien Razakarivony and Frédéric Jurie, GREYC Laboratory (Université de Caen Normandie / CNRS).
- **License / Terms of Use:** Provided free of charge strictly for **academic research, personal experimentation, and teaching purposes**. Commercial and/or industrial use is prohibited without explicit permission from the authors.
- **Citation:**
  ```bibtex
  @article{razakarivony2016vehicle,
    title={Vehicle detection in aerial imagery: A small target detection benchmark},
    author={Razakarivony, S{\'e}bastien and Jurie, Fr{\'e}d{\'e}ric},
    journal={Journal of Visual Communication and Image Representation},
    volume={34},
    pages={187--203},
    year={2016},
    publisher={Elsevier}
  }
  ```

### 2. Sample Aerial Highway Test Footage — *Used in Phase 1 Tracking Evaluation*
- **Asset:** `mixkit-highway-with-cars-in-an-overhead-aerial-view-49853-full-hd.mp4`
- **Source & License:** Mixkit (Envato) — [Mixkit Stock Video Free License](https://mixkit.co/license/#videoFree). Raw video files are excluded from this repository (`.gitignore`) and are not redistributed as standalone stock assets.

### 3. Supported External OBB Benchmarks (Optional / Phase 2 Mappers in `configs/taxonomy.yaml`)
- **DOTA:** Gui-Song Xia et al., *"DOTA: A Large-Scale Dataset for Object Detection in Aerial Images"*, CVPR 2018 (and Jian Ding et al., IEEE TPAMI 2021). Subject to the official DOTA dataset terms of use (academic/research use).
- **FAIR1M:** Xian Sun et al., *"FAIR1M: A Benchmark Dataset for Fine-grained Object Recognition in High-Resolution Remote Sensing Imagery"*, ISPRS JPRS 2022. Subject to the official FAIR1M terms of use.

### 4. Core Open-Source Frameworks
- **Ultralytics YOLO11-OBB & BoT-SORT:** https://github.com/ultralytics/ultralytics (AGPL-3.0 / Enterprise License).
- **PyTorch Image Models (`timm`):** https://github.com/huggingface/pytorch-image-models (Apache-2.0 License).
