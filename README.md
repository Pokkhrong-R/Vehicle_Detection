# Drone Vehicle & Military Species Detection & Tracking (YOLO11-OBB)

Modular Python package + Thin Colab Workbench (T4/L4) for detecting, tracking, and classifying civilian & military vehicle species from **aerial / drone RGB video (`30°–90°` oblique to nadir)**.

> **Release Default (`v3.1-hybrid`):** **Stage 1 `YOLO11m-OBB v2`** (`coarse_6cls_v2_mil/weights/best.pt`) paired with **Stage 2 `ConvNeXt-Tiny v3`** (`species_convnext_tiny_v3.pt`). Stage 1 `v3` (`coarse_6cls_v3/weights/best.pt`) is kept as an optional *High-Sensitivity / Experimental* preset in the Gradio UI.

![Drone Vehicle OBB Detection and Tracking Demo (Default Hybrid v3.1)](assets/demo.gif)

*Demo: Default Hybrid (`Stage 1 YOLO11m-OBB v2` + `Stage 2 ConvNeXt-Tiny v3`) on aerial roundabout traffic (`168811`, 250 frames / ~8.3 s) with `configs/pipeline.yaml` — showing oriented bounding boxes, heading vectors, motion trails, and temporal EMA species voting.*

---

## Architecture Highlights
- **2-Stage Hybrid Pipeline (`configs/pipeline.yaml`):**
  1. **Stage 1 Detector (`YOLO11m-OBB v2`, `imgsz=1024`, `conf=0.35`, `iou=0.45`):** Oriented Bounding Boxes fit rotated vehicles cleanly and provide heading orientation across **6 coarse classes**.
  2. **Drone-Tuned Tracking (`configs/botsort_cmc.yaml`):** BoT-SORT with Visual Camera Motion Compensation (`sparseOptFlow`) to handle drone yaw/pitch/pan without telemetry.
  3. **Interval Upright Cropper + Stage 2 Classifier (`ConvNeXt-Tiny v3`, `128×128`):** Extracts upright rotated crops (`WarpAffine`, `pad_ratio=0.15`), filters small (`<20 px`) or motion-blurred (`sharpness < 15.0`) crops, runs batched classification (`max_batch_size=32`) every `5` frames per Track ID, and aggregates predictions with **Temporal EMA Voting** (`ema_alpha=0.35`, `min_votes=2`, `confidence_threshold=0.55`, `restrict_to_coarse=true`).
- **2-Level Coarse-to-Fine Taxonomy (`configs/taxonomy.yaml`):**
  - **Level 1 — Coarse (6 classes, Stage 1 OBB):** `civilian_light`, `civilian_heavy`, `military_utility`, `armored_vehicle`, `artillery_missile`, `heavy_construction`.
  - **Level 2 — Fine-Grained (16 species defined; 8 active trained classes in Stage 2 v3):**
    - **Active in `species_convnext_tiny_v3.pt` (8):** `sedan`, `truck_cargo`, `military_truck`, `mbt_tank`, `mrap`, `sph_artillery`, `mlrs_sam`, `heavy_construction`.
    - **Defined in taxonomy, inactive/dropped due to `<15` training crops (8):** `suv_van`, `pickup`, `bus`, `ltv_humvee`, `fuel_logistics`, `ifv_apc_tracked`, `apc_wheeled`, `ifv_wheeled`.
- **Operating Envelope:** Designed strictly for **aerial / drone-view RGB footage (`30°–90°` camera pitch)**. Ground-level footage is out of domain.
- **Optional Telemetry Plugin (`src/vehicle_detection/telemetry/`):** RGB-only (`NoOpTelemetryProvider`) by default; extensible to MAVLink/KLV/CSV geo-projection.

---

## Quick Start (Local)
```powershell
pip install -e ".[dev]"
pytest -v tests/
```

Run a smoke test on any video without GPU weights (mock backend):
```powershell
python -m vehicle_detection.cli track --source path/to/video.mp4 --detector-backend mock --classifier-backend mock --output-dir runs/smoke
```

---

## Inference-Only Quickstart (`v3.1-hybrid` Weights)
Release weights and evaluation artifacts are hosted in the **private** Hugging Face repo [`Pokzy/vehicle-detection-phase3-weights`](https://huggingface.co/Pokzy/vehicle-detection-phase3-weights). Authenticate once with `hf auth login` or set `HF_TOKEN`.

| Stage | File in Private HF Repo | Role | SHA-256 |
| :--- | :--- | :--- | :--- |
| **Stage 1 (Default)** | `obb/coarse_6cls_v2_mil/best.pt` | YOLO11m-OBB v2 (6 coarse classes) | `08fec9eb9bebde81c6b0072c5a9c883778144ca377697735962441573472460d` |
| **Stage 2 (Default)** | `classifier/species_convnext_tiny_v3.pt` | ConvNeXt-Tiny v3 (8 active species) | `67a0721c846e6c18aaa22e4cbc0bf0883ae08f7ada4101391b230355f39631f3` |
| **Stage 1 (Optional)** | `obb/coarse_6cls_v3/best.pt` | High-Sensitivity / Experimental v3 | `368cb048612e4f283c546fac05c143cd89db4ce20d036aeb162d03a1b7b540e7` |

### 1. CLI (`vehicle-track`)
```powershell
pip install -e ".[ml]"
hf auth login   # once; or: $env:HF_TOKEN = "hf_..."

$det = python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Pokzy/vehicle-detection-phase3-weights', 'obb/coarse_6cls_v2_mil/best.pt'))"
$clf = python -c "from huggingface_hub import hf_hub_download; print(hf_hub_download('Pokzy/vehicle-detection-phase3-weights', 'classifier/species_convnext_tiny_v3.pt'))"

vehicle-track track --source path/to/video.mp4 --config configs/pipeline.yaml `
  --weights $det --classifier-backend timm --classifier-weights $clf `
  --output-dir runs/inference
```

If local weights already exist under `VehicleDetection_Runs/`, `configs/pipeline.yaml` points directly to the Hybrid default (`coarse_6cls_v2_mil/weights/best.pt` + `species_convnext_tiny_v3.pt`) so `--weights` and `--classifier-weights` can be omitted. Outputs include the tracked MP4, `*_tracks_summary.csv`, and `*_frame_detections.jsonl`.

### 2. Local Web UI (`vehicle-ui` — RTX 3050 6 GB Friendly)
```powershell
pip install -e ".[ml,ui]"
vehicle-ui --port 7860
```
Open `http://127.0.0.1:7860`, upload a drone clip, and click **Run 2-Stage Tracking**:
- **Stage 1 Preset** defaults to **Hybrid Default (`Stage 1 v2 + Stage 2 v3`)**, with **High-Sensitivity / Experimental (`Stage 1 v3 + Stage 2 v3`)** available as a one-click switch.
- Switching the preset updates both the local weight path and the **Download Weights from Private HF Hub** filename (`Pokzy/vehicle-detection-phase3-weights`).
- Outputs are written under `runs/gradio_ui/` (H.264 MP4, CSV summary, and JSONL detections).

### 3. Google Colab (Inference-Only)
```python
# Run from the repository root; set HF_TOKEN via Colab secrets or env var.
!pip -q install -e ".[ml]"

from huggingface_hub import hf_hub_download

DET = hf_hub_download("Pokzy/vehicle-detection-phase3-weights", "obb/coarse_6cls_v2_mil/best.pt")
CLF = hf_hub_download("Pokzy/vehicle-detection-phase3-weights", "classifier/species_convnext_tiny_v3.pt")

!vehicle-track track --source /content/video.mp4 --config configs/pipeline.yaml \
  --weights {DET} --classifier-backend timm --classifier-weights {CLF} \
  --output-dir /content/inference_out
```

---

## 9-Clip Real-Video A/B Benchmark (`v2+v2` vs `v3+v3` vs `Hybrid`)

Evaluated locally on **RTX 3050 Laptop 6 GB** with identical `configs/pipeline.yaml` settings (`imgsz=1024`, `conf=0.35`, `voting.restrict_to_coarse=true`, `output.min_track_frames=3`):

| # | Clip / Scenario | `v2 + v2` (Tracks / Locked / Mil) | `v3 + v3` (Tracks / Locked / Mil) | `Hybrid (S1v2 + S2v3)` Smoke | Key Observation |
| :-: | :--- | :---: | :---: | :---: | :--- |
| 1 | **Mixkit Highway** (Civilian Aerial) | 35 / 33 / **0 mil** | 36 / 34 / **0 mil** | *(inherits S1v2: 0 mil)* | Both clean on highway traffic |
| 2 | **168811** (Aerial Traffic) | 23 / 23 / **0 mil** | 23 / 23 / **0 mil** | *(inherits S1v2: 0 mil)* | Identical civilian stability |
| 3 | **53902** (Aerial Traffic) | 62 / 56 / **0 mil** | 90 / 74 / **0 mil** | *(inherits S1v2: 0 mil)* | Both 0 military FP |
| 4 | **Parade** (Aerial Military, 469f) | **13 / 8 / 2 mil** (`armored_vehicle: 2`, 74.8% cov) | 10 / 2 / 5 mil (`military_utility: 5`, 52.7% cov) | **13 / 8 / 2 mil** (10.7 FPS, 74.8% cov) | S1v2 keeps higher coverage & detects armor |
| 5 | **Iran Parade 1200f** (Ground Stress, OOD) | 46 / 42 / 0 mil | 41 / 35 / 18 mil (high FP on buildings/crowd) | *(OOD ground-level)* | Out of `30°–90°` drone scope |
| 6 | **3741 Construction** (Site B, 602f) | 10 / 10 / **0 mil FP** | 9 / 9 / **9 mil FP** (`military_utility: 9`) | **10 / 10 / 0 mil FP** (4.5 FPS, 95.0% cov) | S1v2 eliminates 9/9 military FP |
| 7 | **Urban Road Construction** | 138 / 87 / **0 mil FP** | 101 / 78 / **10 mil FP** (`mil_util: 6`, `artillery: 4`) | *(inherits S1v2: 0 mil FP)* | S1v2 eliminates 10 military FP |
| 8 | **Tram Track Construction** | 131 / 69 / **0 mil FP** | 247 / 79 / **0 mil FP** | *(inherits S1v2: 0 mil FP)* | Both 0 military FP |
| 9 | **Construction-Generate** | 0 / 0 / **0 mil FP** | 1 / 1 / **1 mil FP** (`artillery_missile: 1`) | *(inherits S1v2: 0 mil FP)* | S1v2 eliminates artillery FP |
| — | **Construction Subtotal (Clips 6–9)** | **0 Military FP** | **20 Military FP** | **0 Military FP** | **Primary reason for Stage 1 rollback** |

### Why Hybrid (`Stage 1 v2` + `Stage 2 v3`) Was Chosen as Default
1. **Zero Construction-to-Military False Positives (`20 → 0` tracks):** Adding `xView` satellite construction tiles and `KIIT-MiTA` in `v3` increased military recall sensitivity on `artillery_missile` (`+19%` on locked test) but introduced **20 false-positive military tracks** across the 4 real drone construction clips (`9` on `3741`, `10` on `Urban Road`, `1` on `Construction-Generate`). Rolling Stage 1 back to `v2` (`locked test mAP50 = 0.6146` vs `0.608` for `v3`) eliminates all 20 military FPs and preserves higher frame coverage on `parade.mp4` (`74.8%` vs `52.7%`).
2. **Stronger Fine-Grained Stage 2 Classifier (`v3`):** `species_convnext_tiny_v3.pt` shares the exact same 6-coarse / 8-active-species mapping as `v2` (`100%` verified with `restrict_to_coarse: true`) while delivering **`Best Val Macro-F1 = 0.8394`** (up from `0.7252`, `+11.4%`) and **`Balanced Acc = 83.10%`** (up from `71.48%`) at identical inference cost.

---

## Known Limitations & Future Work
1. **Satellite-to-Drone Domain Shift on `heavy_construction`:** Training `heavy_construction` boosters relied heavily on `xView` (`0.3m` nadir satellite imagery), which differs significantly in scale, viewing angle, and vehicle models from oblique high-resolution drone footage. On real drone construction sites, `heavy_construction` recall remains low (Stage 1 v2 avoids military FPs by falling back to `civilian_light` rather than triggering false military alarms). Future work should collect in-domain oblique UAV construction imagery.
2. **No Background-Only Hard Negatives (`keep_empty_images: false`):** The training pipeline drops frames with zero labeled vehicles, leaving the detector without explicit negative supervision for non-vehicle structures (aircraft, buildings, rubble, crowds) in cluttered scenes.
3. **`sph_artillery` vs. `mbt_tank` Confusion & Out-of-Scope Ground Angles:** In Stage 2 v3, `sph_artillery` recall is `54%` on val (`28%` confused with `mbt_tank`) and `33%` on held-out test (`56%` confused with `mbt_tank`, `n=9`), largely because `128×128` crops lose long-barrel turret context. In addition, ground-level footage (e.g., street-level parades) is outside the `30°–90°` aerial design envelope and produces elevated background FPs.

---

## Google Colab Training Workbench (T4 16GB / L4 24GB)
1. Upload/clone this repository to Google Drive (`/content/drive/MyDrive/VehicleDetection`).
2. Open **`notebooks/colab_workbench.ipynb`** (all-in-one notebook with collapsible sections and automatic GPU memory cleanup between stages):
   - **Section 1:** Mount Drive, install package, and configure shared paths once.
   - **Section 2:** Map FAIR1M/DOTA/VEDAI/Military/KIIT-MiTA/xView labels into unified 6-class YOLO-OBB format (SAM2.1 `hbb2obb` + pHash dedup + locked test split) and extract upright rotated crops.
   - **Section 3:** Train `yolo11s-obb` (T4) or `yolo11m-obb` (L4) with drone RGB augmentations (`degrees=180`, `copy_paste=0.3`, `scale=0.6`).
   - **Section 4:** Train `convnext_tiny` on upright vehicle crops with imbalance-aware sampling and class-weighted loss.
   - **Section 5:** Run tracking on drone videos and export Annotated MP4 + `frame_detections.jsonl` + `tracks_summary.csv`.

## Documentation & Progress
- **Daily Progress & Task Breakdown (Dec 2026):** [docs/logs/2026-12-daily-progress.md](docs/logs/2026-12-daily-progress.md)
- **Phase 1 Baseline Report (VEDAI + Mixkit Tracking):** [docs/reports/2026-12-08-vehicle-detection-baseline-report.md](docs/reports/2026-12-08-vehicle-detection-baseline-report.md)
- **Phase 3 Real-Video Evaluation Report (Ticket 04):** [docs/reports/2026-12-15-phase3-ticket04-video-eval.md](docs/reports/2026-12-15-phase3-ticket04-video-eval.md)
- **Phase 3 Final Summary Report:** [docs/reports/2026-12-15-phase3-final-report.md](docs/reports/2026-12-15-phase3-final-report.md)

## Storage & Hosting Strategy (Hybrid)
- **GitHub (Git):** Source code (`src/`), configs (`configs/`), Colab workbench (`notebooks/`), unit tests (`tests/`), and public reports (`docs/reports/`, `docs/logs/`).
- **Hugging Face Hub (Private):** Large binary artifacts — trained weights (`Pokzy/vehicle-detection-phase3-weights`), processed OBB dataset archives (`Pokzy/vehicle-detection-obb-processed`), and demo `.mp4` videos (excluded from Git via `.gitignore`).

---

## References, Datasets & Copyrights

> **Notice:** This repository contains source code, configuration files, and evaluation summaries only. External datasets and stock videos are **not** redistributed here and remain the property of their respective copyright holders.

### 1. VEDAI (Vehicle Detection in Aerial Imagery) — *Phase 1 Baseline & Multi-Source Training*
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

### 2. Sample Aerial Highway Test Footage — *Regression Evaluation*
- **Asset:** `mixkit-highway-with-cars-in-an-overhead-aerial-view-49853-full-hd.mp4`
- **Source & License:** Mixkit (Envato) — [Mixkit Stock Video Free License](https://mixkit.co/license/#videoFree). Raw video files are excluded from this repository (`.gitignore`) and are not redistributed as standalone stock assets.

### 3. External Aerial & Military Benchmarks (Mappers in `configs/taxonomy.yaml`)
- **DOTA:** Gui-Song Xia et al., *"DOTA: A Large-Scale Dataset for Object Detection in Aerial Images"*, CVPR 2018 (and Jian Ding et al., IEEE TPAMI 2021). Subject to official DOTA academic/research terms.
- **FAIR1M:** Xian Sun et al., *"FAIR1M: A Benchmark Dataset for Fine-grained Object Recognition in High-Resolution Remote Sensing Imagery"*, ISPRS JPRS 2022. Subject to official FAIR1M terms.
- **KIIT-MiTA & xView1:** Used as Phase 3 rare-class boosters under **CC BY-NC 4.0** (research / non-commercial use only).

### 4. Core Open-Source Frameworks
- **Ultralytics YOLO11-OBB & BoT-SORT:** https://github.com/ultralytics/ultralytics (AGPL-3.0 / Enterprise License).
- **PyTorch Image Models (`timm`):** https://github.com/huggingface/pytorch-image-models (Apache-2.0 License).
