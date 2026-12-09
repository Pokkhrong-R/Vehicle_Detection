# 04: Persist Processed OBB Archive to Private Hugging Face Dataset

**What to build / run:**
Run Cell `2.5` of `notebooks/colab_workbench.ipynb` to pack `/content/processed_obb` into an uncompressed `.tar` archive (`processed_obb.tar`) and upload it to the user's Private Hugging Face Dataset repository, then verify fast pull-back via `download_archive_from_hf` so future Colab sessions skip SAM conversion.

**Blocked by:**
`03-assemble-dedup-qc-and-stage2-crops`

**Status:** done (2026-12-09)

### Key Files
- `src/vehicle_detection/data/pull_datasets.py` (`upload_archive_to_hf`, `download_archive_from_hf`)
- `notebooks/colab_workbench.ipynb` (Cells `2.1`, `2.5`)

### Acceptance Criteria
- [x] `processed_obb.tar` is uploaded to the Private Hugging Face Dataset (`HF_PROCESSED_REPO`) using `HF_TOKEN` from Colab Secrets.
- [x] Round-trip verification (`download_archive_from_hf` into a temp directory) succeeds and contains valid `dataset.yaml`, `images/{train,val,test}`, `labels/{train,val,test}`, and `fine_labels_manifest.jsonl`.
- [x] Update `docs/logs/2026-12-daily-progress.md` with final dataset counts and HF dataset link.

### Outcome / Results (2026-12-09)
- **Uploaded Archive:** `processed_obb.tar` (`5,509.3 MB`) uploaded to Private Hugging Face Dataset `Pokzy/vehicle-detection-obb-processed` (`https://huggingface.co/datasets/Pokzy/vehicle-detection-obb-processed`).
- **Round-Trip Verification:** `download_archive_from_hf` cleanly restored `dataset.yaml` and `7,511` train images in temp verification directory.
- **Daily Log:** Updated `docs/logs/2026-12-daily-progress.md` and pushed in commit `79327eb`.
