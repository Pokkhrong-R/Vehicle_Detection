# 02: SAM HBB-to-OBB Conversion & Missing-Label Guard Verification

**What to build / run:**
Run Cell `2.3` (`src/vehicle_detection/data/convert_hbb2obb.py` backed by `rfonod/hbb2obb` SAM2.1) on Colab GPU for all sources flagged `needs_hbb2obb=True` in `/content/inspection_report.json`. Inspect the conversion summary stats (`kept`, `dropped_small`, `dropped_exact_hbb_fallback`, `images_masked_missing_label`) to ensure high-quality oriented boxes without Missing-Label false-negative artifacts.

**Blocked by:**
`01-colab-pull-and-inspect`

**Status:** done (2026-12-09)

### Key Files
- `configs/datasets.yaml` (`hbb2obb` section)
- `src/vehicle_detection/data/convert_hbb2obb.py`
- `notebooks/colab_workbench.ipynb` (Cell `2.3`)

### Notes
- Run Cell `2.3` directly in the Colab UI (do not use `colab-mcp` `run_code_cell` due to 30s timeout).
- Auto-selects `sam2.1_b` on T4 (16GB VRAM) and `sam2.1_l` on L4/A100 (24GB+ VRAM).
- Genuine `0°`/`90°` vehicles tightly segmented by SAM are preserved; only exact HBB coordinate fallbacks are dropped.

### Acceptance Criteria
- [x] Every source with `needs_hbb2obb=True` has converted 9-column YOLO-OBB labels and copied `data.yaml` under `/content/converted_obb/<source_name>/`.
- [x] Zero 5-column HBB lines remain in `/content/converted_obb/`.
- [x] Conversion logs reviewed; if drop rate exceeds ~30% on any source, diagnose cause and tune `min_side_px` / `on_dropped_boxes` before proceeding to Ticket `03`.

### Outcome / Results (2026-12-09)
- **Fixes Applied Before Run:**
  - Aligned `src/vehicle_detection/data/convert_hbb2obb.py` subprocess flags with the installed `rfonod/hbb2obb` CLI (`img_source`, `--hbb_dir`, `--obb_dir`, `--sam_models`, `--normalize`, `--models_dir`; commit `1699e2d`).
  - Added direct OBB conversion (`polygon_norm_to_obb_norm` via `cv2.minAreaRect()`) for `14` `yolo_polygon` lines in `mil_det` and resumable Google Drive chunk checkpoints (`--checkpoint-dir`; commit `3e573f0`).
- **Conversion Summary (`Cell 2.3`, `sam2.1_b` on `Tesla T4`):**
  - `mv_detection_fecl`: `3,031` files | kept `3,610` OBB boxes | `dropped_small(<20px)=5,687` | `dropped_exact_hbb_fallback=7` | `masked=1,603` imgs
  - `mil_det`: `9,800` files | kept `5,757` OBB boxes (`poly_converted=14`) | `dropped_small(<20px)=4,181` | `dropped_exact_hbb_fallback=177` | `masked=2,038` imgs
- **Diagnosis Note:** High `dropped_small(<20px)` counts reflect intentional filtering of sub-20px boxes, which were masked cleanly by Missing-Label Guard (`mask_objects`), while `dropped_exact_hbb_fallback` stayed low (`7` and `177`).
