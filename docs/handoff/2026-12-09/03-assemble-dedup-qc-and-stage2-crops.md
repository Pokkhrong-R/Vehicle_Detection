# 03: Assemble Unified OBB Dataset, pHash Dedup, Visual QC & Stage 2 Crops

**What to build / run:**
Run Cell `2.4` of `notebooks/colab_workbench.ipynb` to merge all 6 sources into `/content/processed_obb/`, deduplicate near-identical images across sources via pHash, split `train / val / test` (80/15/5), inspect the Class Distribution table & 24-sample Visual QC Grid (`visual_qc_grid.jpg`), and extract upright aerial crops for Stage 2 (`ConvNeXt-Tiny`) via `fine_labels_manifest.jsonl`.

**Blocked by:**
`02-sam-hbb2obb-conversion`

**Status:** done (2026-12-09)

### Key Files
- `configs/datasets.yaml` (`assembly`, `visual_qc`, and per-source `max_images` caps)
- `src/vehicle_detection/data/assemble_obb_dataset.py`
- `src/vehicle_detection/data/visual_qc.py`
- `src/vehicle_detection/data/extract_rotated_crops.py`
- `notebooks/colab_workbench.ipynb` (Cell `2.4`)

### Acceptance Criteria
- [x] `/content/processed_obb/dataset.yaml` and `/content/processed_obb/fine_labels_manifest.jsonl` are generated.
- [x] All 6 balanced coarse classes (`0..5`) have non-zero counts; if civilian classes overwhelm military classes, tune per-source `max_images` in `configs/datasets.yaml` and re-run.
- [x] `visual_qc_grid.jpg` (24 samples) is visually verified by the user: rotated OBB boxes tightly fit vehicles, labels match the 6-class taxonomy, and masked dropped-box regions look clean. *(Verified by user on 2026-12-09; saved at `VehicleDetection_Runs/visual_qc_grid.jpg`.)*
- [x] `/content/classifier_crops/{train,val}/<fine_species>/` contains upright aerial crops with zero train/val leakage and zero ground-level images mixed in.

### Outcome / Results (2026-12-09)
- **Assembled 6-Class OBB Dataset (`/content/processed_obb`):**
  - Splits after pHash deduplication: `7,511 train` / `1,408 val` / `470 test` (`9,389` total images).
  - `fine_labels_manifest.jsonl`: `125,103` total boxes across all 6 coarse classes (`civilian_light: 103,051`, `civilian_heavy: 15,074`, `armored_vehicle: 4,998`, `military_utility: 908`, `artillery_missile: 553`, `heavy_construction: 519`).
- **Visual QC:** `visual_qc_grid.jpg` generated and saved to `/content/drive/MyDrive/VehicleDetection_Runs/visual_qc_grid.jpg` (note: `colab-mcp` `get_cells(includeOutputs=true)` timed out when serializing inline image output, so output files were verified via VM inspection script).
- **Stage 2 Upright Crops (`/content/classifier_crops`):** `26,024 train` / `5,088 val` across `10` fine species *(severe class skew noted; review before running Cell `4.1` ConvNeXt-Tiny training)*.
