# 01: Colab Multi-Source Pull & Inspection Audit

**What to build / run:**
Pull all 6 configured datasets directly onto Colab fast SSD (`/content/raw_data/`) via Cell `1.1` → `2.1` → `2.2` of `notebooks/colab_workbench.ipynb`, generate `/content/inspection_report.json`, and resolve any real-world format or label-mapping mismatches discovered during inspection (such as Hugging Face `.parquet` export for `blanchon/FAIR1M` or unmapped target vehicle classes in Roboflow projects).

**Blocked by:**
None (can start immediately; requires `ROBOFLOW_API_KEY` & `HF_TOKEN` in Colab Secrets)

**Status:** done (2026-12-09)

### Key Files
- `configs/datasets.yaml`
- `configs/taxonomy.yaml`
- `src/vehicle_detection/data/pull_datasets.py`
- `src/vehicle_detection/data/inspect_datasets.py`
- `notebooks/colab_workbench.ipynb` (Cells `1.1`, `2.1`, `2.2`)

### Acceptance Criteria
- [x] Colab Cell `1.1` clones/pulls latest `main` from GitHub and installs `.[ml,data]` cleanly.
- [x] Cell `2.1` pulls all enabled Group A & Group B sources into `/content/raw_data/<source_name>/`.
- [x] Cell `2.2` outputs `/content/inspection_report.json` with `image_count > 0` for every enabled source.
- [x] Every source's format is accurately identified (`yolo_obb_9col`, `yolo_hbb_5col`, `dota_poly`, or `vedai_14col`).
- [x] If any target vehicle class appears in `unmapped_classes`, update `configs/taxonomy.yaml`, add a unit test in `tests/test_taxonomy.py`, and confirm tests pass.

### Outcome / Results (2026-12-09)
- **Colab Environment (`Cell 1.1`):** Mounted Google Drive and verified `Tesla T4` (`14.6 GB VRAM`).
- **Pre-Merge Audit (`Cell 2.2`):**
  - `vedai_512`: `1,246` images
  - `fair1m`: `1,733` images / `1,732` XMLs (added FAIR1M XML parser `parse_fair1m_xml` in commit `3e573f0` stripping the 5th duplicate closing point in `<points>`)
  - `aerial_vehicle_obb`: `29,125` images
  - `mv_detection_fecl`: `3,031` images (`needs_hbb2obb=YES`)
  - `mil_det`: `9,800` images (`needs_hbb2obb=YES`)
  - `mvrsd_dataset`: disabled (`enabled: false` in `configs/datasets.yaml`)
- **Taxonomy & Tests:** Mapped `Civilian car`, `Engineeer-vehicle`, `Technical`, `Signal-EWar`, `AAA` (`3e573f0`) and `heavy vehicle` → `armored_vehicle` (`fine: null`, `06ef609` after inspecting `heavy_vehicle_grid.jpg`). All **20/20** unit tests passed on Python 3.10.
