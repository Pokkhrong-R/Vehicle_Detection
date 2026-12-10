# 04: End-to-End Video Tracking Verification (Real 2-Stage Pipeline)

**What to build / run:**
Run **Cell `5.1`** and **Cell `5.2`** in `notebooks/colab_workbench.ipynb` using the real trained weights from both stages (`coarse_6cls_v2_mil/weights/best.pt` + `classifier/species_convnext_tiny.pt`, automatically switching `CLF_BACKEND` from `mock` to `timm`) on the Mixkit highway aerial video (and any additional drone footage placed in `VehicleDetection_Runs/videos/`).

**Blocked by:**
`01-resume-stage1-obb-28-to-50`, `03-train-stage2-species-classifier`

**Status:** done

### Key Files
- `notebooks/colab_workbench.ipynb` (Cells `5.1`, `5.2`)
- `configs/pipeline.yaml`
- `src/vehicle_detection/pipeline/video_pipeline.py`
- Outputs: `/content/drive/MyDrive/VehicleDetection_Runs/track_out/*_{tracked.mp4,tracks_summary.csv,frame_detections.jsonl}`

### Acceptance Criteria
- [x] Cell `5.1` confirms `OBB weights: .../coarse_6cls_v2_mil/weights/best.pt` and `Classifier: timm (.../species_convnext_tiny.pt)`.
- [x] Video tracking completes end-to-end with stable FPS and generates annotated MP4, JSONL, and CSV summary.
- [x] `tracks_summary.csv` maintains P2 invariants: `0` tracks with `frame_count < 3` (`min=4`, `max=91`), `100%` consistency between `coarse_name` (`civilian_light: 35`) and locked `fine_species` (`sedan: 33`), and `0` false military classifications on civilian highway vehicles.
- [x] Visual spot-check of annotated video confirms clean OBB orientation, stable track IDs, and accurate species labels.
