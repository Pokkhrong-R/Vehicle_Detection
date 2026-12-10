# 05: Upload Trained Weights to Hugging Face Hub & Update Progress Log

**What to build / run:**
Archive final Phase 2 weights (`coarse_6cls_v2_mil/weights/best.pt`, `classifier/species_convnext_tiny.pt`, and `results.csv` / `confusion_matrix_normalized.png`) to a Private Hugging Face Model repo (optional ONNX FP16 export via Cell `3.3`), and record all final Stage 1, Stage 2, and End-to-End metrics in `docs/logs/2026-12-daily-progress.md`.

**Blocked by:**
`02-eval-stage1-obb-per-class`, `04-e2e-video-tracking-real-2stage`

**Status:** done

### Key Files
- `docs/logs/2026-12-daily-progress.md`
- `notebooks/colab_workbench.ipynb` (Cell `3.3` optional ONNX export)

### Acceptance Criteria
- [x] Final `best.pt` (`42.32 MB`) and `species_convnext_tiny.pt` (`111.38 MB`) backed up safely on both Google Drive and Private Hugging Face Hub (`Pokzy/vehicle-detection-phase2-weights`).
- [x] `docs/logs/2026-12-daily-progress.md` and `docs/reports/2026-12-08-vehicle-detection-baseline-report.md` updated with final Epoch 50 OBB metrics, Stage 2 Classifier Macro-F1 / per-class F1, and Real 2-Stage Tracking metrics.
- [x] All tickets `01`–`05` in `docs/handoff/2026-12-10/00-handoff.md` updated with outcomes and marked `done`.
- [x] Local changes committed and pushed to `main` (excluding `docs/notes/how-it-works-simple.md`).
