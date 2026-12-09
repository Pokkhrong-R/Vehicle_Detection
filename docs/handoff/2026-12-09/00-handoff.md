# Agent Handoff — VehicleDetection (2026-12-09)

## 1. Current State Snapshot
* **Repository:** `https://github.com/Pokkhrong-R/Vehicle_Detection.git`
* **Branch / Commit:** `main` @ `79327eb`
* **Test Suite Status:** **20/20 Unit Tests Passing** (`$env:PYTHONPATH='src'`, `tests/test_*.py` on Python 3.10)
* **Stage 1 Taxonomy (6 Balanced Coarse Classes — `configs/taxonomy.yaml`):**
  * `0`: `civilian_light` (`sedan`, `suv_van`, `pickup`)
  * `1`: `civilian_heavy` (`truck_cargo`, `bus` — includes FAIR1M `Truck Tractor`)
  * `2`: `military_utility` (`ltv_humvee`, `military_truck`, `fuel_logistics`)
  * `3`: `armored_vehicle` (`mbt_tank`, `ifv_apc_tracked`, `apc_wheeled`, `ifv_wheeled`, `mrap`)
  * `4`: `artillery_missile` (`sph_artillery`, `mlrs_sam`)
  * `5`: `heavy_construction` (`heavy_construction` — Hard-Negative buffer: `Excavator`, `Tractor`, `MCV`)

## 2. Key Files
* **Dataset Registry:** `configs/datasets.yaml` (6 sources configured; 5 active: VEDAI 512, FAIR1M `max_images=4000`, Kaggle Aerial OBB `max_images=3000`, Roboflow `mv_detection_fecl`, `mil_det`; `mvrsd_dataset` set to `enabled: false`)
* **Pipeline Modules (`src/vehicle_detection/data/`):**
  * `pull_datasets.py` — Multi-source pull + Private HF `.tar` upload/download
  * `inspect_datasets.py` — Pre-merge format & class audit (`inspection_report.json`)
  * `convert_hbb2obb.py` — `rfonod/hbb2obb` (SAM2.1) wrapper + exact-HBB fallback filter (keeps genuine `0°/90°` vehicles) + Missing-Label Guard (`mask_objects` / `drop_image` / `warn`)
  * `assemble_obb_dataset.py` — Unified 9-col OBB + seeded `max_images` cap + pHash dedup + `fine_labels_manifest.jsonl`
  * `visual_qc.py` — 24-sample annotated OBB contact sheet
  * `extract_rotated_crops.py` — Stage 2 upright crops (`--manifest` mode, split-preserving)
* **Colab Workbench:** `notebooks/colab_workbench.ipynb` (Section 1 clones/pulls from GitHub; Section 2 runs `2.1`–`2.5`)
* **Daily Log:** `docs/logs/2026-12-daily-progress.md`

## 3. Prerequisites & Operational Rules
* **Colab Secrets Required (set by user in Colab UI):**
  * `ROBOFLOW_API_KEY`
  * `HF_TOKEN`
  * Set `HF_PROCESSED_REPO` in Cell `2.1` (configured: `Pokzy/vehicle-detection-obb-processed`)
* **Hard Constraints:**
  * **Never** commit or push `docs/notes/how-it-works-simple.md` (private user reading note).
  * **Never** run long GPU jobs (>30s, e.g. SAM `hbb2obb`, full video tracking, YOLO training) via `colab-mcp` `run_code_cell` (30s timeout) — ask the user to run those cells directly in Colab UI.
  * **Never** convert 5-col HBB to 0-degree OBB rectangles directly; always use SAM `hbb2obb`.
  * **Never** mix ground-level vehicle photos into Stage 1 or Stage 2 aerial primary training sets.

## 4. Ticket Queue & Completion Summary

| Ticket | Title | Blocked By | Status | Result Summary (2026-12-09) |
| :--- | :--- | :--- | :--- | :--- |
| [01](./01-colab-pull-and-inspect.md) | `01-colab-pull-and-inspect` | None | `done` | Pulled 5 enabled sources (`vedai_512`: 1,246; `fair1m`: 1,733; `aerial_vehicle_obb`: 29,125; `mv_detection_fecl`: 3,031; `mil_det`: 9,800); added FAIR1M XML parser (`3e573f0`) & taxonomy mappings (`06ef609`). |
| [02](./02-sam-hbb2obb-conversion.md) | `02-sam-hbb2obb-conversion` | `01` | `done` | Fixed `hbb2obb` CLI flags (`1699e2d`); `sam2.1_b` kept `3,610` OBBs (`mv_detection_fecl`) & `5,757` OBBs (`mil_det`, `poly_converted=14`) with Drive checkpoints. |
| [03](./03-assemble-dedup-qc-and-stage2-crops.md) | `03-assemble-dedup-qc-and-stage2-crops` | `02` | `done` | Assembled `9,389` deduped images (`7,511` train / `1,408` val / `470` test), `125,103` manifest boxes across 6 classes, `visual_qc_grid.jpg` saved to Drive & user-verified, `26,024 / 5,088` Stage 2 crops across 10 species. |
| [04](./04-persist-hf-private-archive.md) | `04-persist-hf-private-archive` | `03` | `done` | Uploaded `processed_obb.tar` (`5,509.3 MB`) to `Pokzy/vehicle-detection-obb-processed`; round-trip restore verified; daily log updated (`79327eb`). |
| [05](./05-reverify-p2-mixkit-tracking.md) | `05-reverify-p2-mixkit-tracking` | None (Parallel) | `done` | Mixkit `339` frames @ `7.7 Avg FPS`, `39` unique tracks, `0` tracks `< 3` frames, `100%` `coarse_name` ↔ `fine_species` consistency. |

## 5. Ready for Next Phase (Phase 2 Training — Lead Handoff Notes)
* **Fast Runtime Restore:** Run Cell `1.1` → Cell `2.1` with `FAST_PULL_FROM_HF = True` and `HF_PROCESSED_REPO = 'Pokzy/vehicle-detection-obb-processed'` (~1–2 min to restore `/content/processed_obb`; skips raw pulls & SAM `hbb2obb`).
* **Cell `3.1` (`YOLO11s-OBB` @ `imgsz=1024`, `batch=8` on `Tesla T4`):** Estimated ~6.5–8.5 min/epoch (`7.16×` baseline dataset size): `100 ep ≈ 10–14 h` (Colab session timeout risk), `50 ep ≈ 5.5–7 h`, `30 ep ≈ 3.2–4.2 h`. Consider `EPOCHS=30–50` on T4 or switching runtime to `L4`.
* **Cell `4.1` (`ConvNeXt-Tiny` @ `128×128`, `batch=64`, `25 ep`):** Estimated ~15–28 min (~35–65 s/epoch). Two blockers to address first: (1) re-run `extract_rotated_crops --manifest` if changing runtime (`processed_obb.tar` excludes `/content/classifier_crops`), and (2) resolve severe crop imbalance (`sedan: 20,221` vs `ltv_humvee: 5`, `suv_van: 7`, `heavy_construction: 20`) via class weights / `WeightedRandomSampler` or crop filter tuning.
