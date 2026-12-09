# 05: Upload Trained Weights to Hugging Face Hub & Update Progress Log

**What to build / run:**
Archive final Phase 2 weights (`coarse_6cls_v2_mil/weights/best.pt`, `classifier/species_convnext_tiny.pt`, and `results.csv` / `confusion_matrix_normalized.png`) to a Private Hugging Face Model repo (optional ONNX FP16 export via Cell `3.3`), and record all final Stage 1, Stage 2, and End-to-End metrics in `docs/logs/2026-12-daily-progress.md`.

**Blocked by:**
`02-eval-stage1-obb-per-class`, `04-e2e-video-tracking-real-2stage`

**Status:** todo

### Key Files
- `docs/logs/2026-12-daily-progress.md`
- `notebooks/colab_workbench.ipynb` (Cell `3.3` optional ONNX export)

### Acceptance Criteria
- [ ] Final `best.pt` and `species_convnext_tiny.pt` backed up safely on both Google Drive and Private Hugging Face Hub.
- [ ] `docs/logs/2026-12-daily-progress.md` updated with final Epoch 50 OBB metrics, Stage 2 Classifier Macro-F1 / per-class F1, and Real 2-Stage Tracking metrics.
- [ ] All tickets `01`–`05` in `docs/handoff/2026-12-10/00-handoff.md` updated with outcomes and marked `done`.
- [ ] Local changes committed and pushed to `main` (excluding `docs/notes/how-it-works-simple.md`).
