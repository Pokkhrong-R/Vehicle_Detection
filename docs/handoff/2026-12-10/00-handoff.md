# Agent Handoff — VehicleDetection (2026-12-10)

## 1. Current State Snapshot
* **Repository:** `https://github.com/Pokkhrong-R/Vehicle_Detection.git` (`main`)
* **Dataset Archive (Ready for Fast-Pull):** `Pokzy/vehicle-detection-obb-processed` (`processed_obb.tar`, `5,509.3 MB`, `7,511` train / `1,408` val / `470` test across 6 balanced coarse classes)
* **Stage 1 OBB Training (`coarse_6cls_v2_mil`):**
  * Model: `yolo11m-obb.pt` | `imgsz=1024` | `batch=16` | `epochs=50` | `close_mosaic=10` (trained on **Colab L4**)
  * Progress: **27 / 50 epochs completed** (`2.68 h`, ~`6 min/epoch`)
  * Latest Metrics: Best `mAP50 = 0.5292` (Ep 26), Best `mAP50-95 = 0.2659` (Ep 27), `Precision = 0.5984`, `Recall = 0.5098`, losses still decreasing monotonically
  * Saved Checkpoints on Drive (`/content/drive/MyDrive/VehicleDetection_Runs/obb/coarse_6cls_v2_mil/weights/`): `last.pt`, `best.pt`, `epoch0.pt`, `epoch10.pt`, `epoch20.pt`
* **Stage 2 Species Classifier (`ConvNeXt-Tiny`):** Not trained yet (`classifier/species_convnext_tiny.pt` missing). `Cell 4.1` in `notebooks/colab_workbench.ipynb` is ready with auto-crop extraction, `<15` rare-class filtering, `sqrt`-smoothed `WeightedRandomSampler`, and Macro-F1 checkpointing.
* **End-to-End Video Tracking:** Currently only verified on `coarse_6cls_v1` + `mock` classifier; awaiting real 2-stage test with `coarse_6cls_v2_mil/weights/best.pt` + `species_convnext_tiny.pt`.

## 2. Operational Rules & Prerequisites
* **Colab Runtime:** Select **GPU L4** (VRAM >= 20 GB) when resuming `coarse_6cls_v2_mil` (`last.pt` has `batch=16` baked in for `yolo11m-obb @ 1024`; resuming on T4 risks CUDA OOM).
* **Session Startup Order:** Always run `Cell 1.1` (Mount Drive + `git pull`) → `Cell 2.1` (`FAST_PULL_FROM_HF = True`, ~1–2 min) before running `Cell 3.1`, `3.2`, or `4.1`.
* **Colab Secrets Required:** `HF_TOKEN` (for Private HF Dataset Fast-Pull and final Model Hub upload).
* **Hard Constraints:**
  * **Never** commit or push `docs/notes/how-it-works-simple.md`.
  * **Never** run long GPU jobs (>30s, e.g. YOLO training, ConvNeXt training, full video tracking) via `colab-mcp` `run_code_cell` — ask the user to click Run directly in Colab UI.

## 3. Ticket Queue (Phase 2 Completion)

| Ticket | Title | Blocked By | Est. Time (L4) | Status |
| :--- | :--- | :--- | :---: | :---: |
| [01](./01-resume-stage1-obb-28-to-50.md) | `01-resume-stage1-obb-28-to-50` | None | ~2.3 h | `todo` |
| [02](./02-eval-stage1-obb-per-class.md) | `02-eval-stage1-obb-per-class` | `01` | ~5 min | `todo` |
| [03](./03-train-stage2-species-classifier.md) | `03-train-stage2-species-classifier` | None (Parallel) | ~12–15 min | `todo` |
| [04](./04-e2e-video-tracking-real-2stage.md) | `04-e2e-video-tracking-real-2stage` | `01`, `03` | ~5 min | `todo` |
| [05](./05-hf-model-upload-and-phase2-log.md) | `05-hf-model-upload-and-phase2-log` | `02`, `04` | ~10 min | `todo` |
