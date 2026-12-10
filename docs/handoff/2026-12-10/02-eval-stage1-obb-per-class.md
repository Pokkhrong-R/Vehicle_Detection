# 02: Stage 1 OBB Evaluation & Per-Class Error Analysis

**What to build / run:**
Run **Cell `3.2`** in `notebooks/colab_workbench.ipynb` against `coarse_6cls_v2_mil/weights/best.pt` on both `val` and `test` splits to obtain per-class Precision/Recall/mAP50/mAP50-95 across all 6 coarse classes, inspect the normalized confusion matrix (especially military classes vs `heavy_construction`), and compare best metrics against `coarse_6cls_v1`.

**Blocked by:**
`01-resume-stage1-obb-28-to-50`

**Status:** done

### Key Files
- `notebooks/colab_workbench.ipynb` (Cell `3.2`)
- Drive outputs: `/content/drive/MyDrive/VehicleDetection_Runs/obb/coarse_6cls_v2_mil_eval_{val,test}/`

### Acceptance Criteria
- [x] `Cell 3.2` runs on `EVAL_SPLIT = 'val'` and `EVAL_SPLIT = 'test'` without errors.
- [x] Per-class table captured for all 6 classes (`civilian_light`, `civilian_heavy`, `military_utility`, `armored_vehicle`, `artillery_missile`, `heavy_construction`).
- [x] `confusion_matrix_normalized.png` reviewed for false positives between `armored_vehicle` / `artillery_missile` and `heavy_construction`.
- [x] Side-by-side comparison table (`coarse_6cls_v1` vs `coarse_6cls_v2_mil`) recorded for the Phase 2 report.
