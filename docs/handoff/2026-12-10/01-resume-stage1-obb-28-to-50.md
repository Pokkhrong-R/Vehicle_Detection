# 01: Resume Stage 1 OBB Detector (`coarse_6cls_v2_mil` Epoch 28 → 50)

**What to build / run:**
Restore `/content/processed_obb` via Private HF Fast-Pull on a **Colab L4** runtime and resume `yolo11m-obb` (`coarse_6cls_v2_mil`) from `weights/last.pt` (Epoch 27) through Epoch 50, capturing the `close_mosaic=10` final refinement phase (Epochs 41–50).

**Blocked by:**
None (requires Colab **L4** GPU + `HF_TOKEN` in Colab Secrets)

**Status:** done

### Key Files
- `notebooks/colab_workbench.ipynb` (Cells `1.1`, `2.1`, `3.1`)
- Drive checkpoint: `/content/drive/MyDrive/VehicleDetection_Runs/obb/coarse_6cls_v2_mil/weights/last.pt`

### Execution Steps (Colab UI)
1. Connect to **GPU L4** runtime.
2. Run **Cell `1.1`** (Mount Drive, `git pull --ff-only`, install `.[ml,data]`).
3. Run **Cell `2.1`** with `FAST_PULL_FROM_HF = True` and `HF_PROCESSED_REPO = 'Pokzy/vehicle-detection-obb-processed'` (~1–2 min).
4. Run **Cell `3.1`** with `RESUME = True` (default). Confirm log prints `Resuming training from .../last.pt` starting at Epoch `28/50`.

### Acceptance Criteria
- [x] Training resumes cleanly at Epoch `28/50` without restarting from Epoch 1 or CUDA OOM.
- [x] Training completes Epoch `50/50` (or triggers `patience=20` early stopping after plateau).
- [x] `results.csv` records all completed epochs and `results.png`, `best.pt`, `last.pt` are saved in Google Drive under `VehicleDetection_Runs/obb/coarse_6cls_v2_mil/`.
- [x] Final `best.pt` surpasses Epoch 27 checkpoint (`mAP50 = 0.6508 > 0.5292`, `mAP50-95 = 0.3463 > 0.2659` at Ep 49).
