# 05: Re-Verify P2 Tracking Hardening on Mixkit Highway Video

**What to build / run:**
Run Cell `5.1` + `5.2` of `notebooks/colab_workbench.ipynb` on the Mixkit Full-HD highway drone clip using the Phase 1 `coarse_6cls_v1/weights/best.pt` and the hardened P2 pipeline code (`min_track_frames: 3`, `detector.conf: 0.35`, Majority Vote coarse class, and locked `coarse_name` ↔ `fine_species` consistency), then log before/after metrics in `docs/logs/2026-12-daily-progress.md`.

**Blocked by:**
None (can run in parallel with Ticket `01`)

**Status:** done (2026-12-09)

### Key Files
- `configs/pipeline.yaml`
- `src/vehicle_detection/pipeline/video_pipeline.py`
- `src/vehicle_detection/classifier/species_classifier.py`
- `notebooks/colab_workbench.ipynb` (Cells `5.1`, `5.2`)
- `docs/logs/2026-12-daily-progress.md`

### Acceptance Criteria
- [x] Run Cell `5.1` directly in Colab UI (avoid `colab-mcp` 30s timeout).
- [x] `*_tracks_summary.csv` contains zero 1–2 frame noise tracks (all rows have `frames >= 3`).
- [x] Every locked row has `coarse_name` matching `taxonomy.fine_to_coarse[fine_species]`.
- [x] Summary metrics recorded under `2026-12-09` in `docs/logs/2026-12-daily-progress.md`.

### Outcome / Results (2026-12-09)
- **Tracking Run (`Cells 5.1`–`5.2`):** Executed on `mixkit-highway-with-cars-in-an-overhead-aerial-view-49853-full-hd.mp4` (`339` frames) using `coarse_6cls_v1/weights/best.pt` + `mock` classifier backend (synced Cell `5.1` fallback logic in commit `79327eb`).
- **Metrics:**
  - `39` unique tracks @ `7.7 Avg FPS`
  - `MIN_FRAME_COUNT = 3` (`0` tracks with `< 3` frames)
  - `100%` consistency between `coarse_name` and `fine_species` (`civilian_heavy` ↔ `truck_cargo`: 17 + unlocked 3; `civilian_light` ↔ `sedan`: 14 + unlocked 5).
- **Daily Log:** Metrics recorded under `2026-12-09` in `docs/logs/2026-12-daily-progress.md` (`79327eb`).
