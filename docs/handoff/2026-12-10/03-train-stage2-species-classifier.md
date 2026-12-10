# 03: Train Stage 2 Fine-Grained Species Classifier (`ConvNeXt-Tiny`)

**What to build / run:**
Run **Cell `4.1`** in `notebooks/colab_workbench.ipynb` to auto-extract Stage 2 upright rotated crops (`128×128`) from `/content/processed_obb/fine_labels_manifest.jsonl` (if not already present) and train `convnext_tiny` (25 epochs) with imbalance-aware `WeightedRandomSampler` (`1 / sqrt(cnt)`), `MIN_TRAIN_SAMPLES = 15`, and Macro-F1 checkpointing.

**Blocked by:**
None (only requires `Cell 1.1` + `Cell 2.1` Fast-Pull; can run before or after Ticket `01` on either L4 or T4)

**Status:** done

### Key Files
- `notebooks/colab_workbench.ipynb` (Cell `4.1`)
- `src/vehicle_detection/data/extract_rotated_crops.py`
- `src/vehicle_detection/classifier/species_classifier.py`
- Output checkpoint: `/content/drive/MyDrive/VehicleDetection_Runs/classifier/species_convnext_tiny.pt`

### Acceptance Criteria
- [x] Stage 2 upright crops extracted to `/content/classifier_crops/{train,val}` cleanly.
- [x] Ultra-rare classes (`< 15` train samples: `ltv_humvee`, `suv_van`) filtered out cleanly; remaining active species (8 classes) logged with train/val counts.
- [x] Training completes 25 epochs and saves best Macro-F1 checkpoint (`0.7252`, Val Acc `96.48%`, Bal Acc `71.48%`) to `VehicleDetection_Runs/classifier/species_convnext_tiny.pt` with `'state_dict'` and `'classes'` keys.
- [x] Per-class Precision / Recall / F1 table inspected (minority military classes `mrap=0.701`, `mlrs_sam=0.773`, `sph_artillery=0.710`, `mbt_tank=0.950` strong; `heavy_construction=0.000` on 11 val samples logged as Phase 3 data-augmentation target).
