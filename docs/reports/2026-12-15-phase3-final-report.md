# รายงานสรุป: Phase 3 — Dataset v3, Stage 1/2 v3 และ Real-Video Evaluation

**วันที่จัดทำ:** 15 ธันวาคม 2026

**สถานะ:** ✅ ปิด Phase 3 (Tickets 01–05) — มีข้อจำกัดคุณภาพที่ Set B ของ Ticket 04 (ดูข้อ 5) ซึ่งบันทึกเป็น follow-up tuning ไว้แล้ว

**Release:**
- **Private HF Model Repo (ใหม่):** https://huggingface.co/Pokzy/vehicle-detection-phase3-weights
- **Private HF Dataset Repo (เดิม):** https://huggingface.co/datasets/Pokzy/vehicle-detection-obb-processed (`processed_obb_v3.tar`)
- **Source code / README:** https://github.com/Pokkhrong-R/Vehicle_Detection

**Stack:** Python 3.10.11, Ultralytics 8.4.226, timm 1.0.32, torch 2.14.1+cu130, RTX 3050 Laptop 6 GB (inference), Colab GPU L4 (training)

---

## 1. ภาพรวมงาน Phase 3

| Ticket | ขอบเขต | สรุปผล |
| :--- | :--- | :--- |
| 01 | Assemble dataset v3 + lock v2 test split | ✅ Locked test 470/470, `missing=0`, `test_v3_new=0`; เพิ่มข้อมูล `artillery_missile`, `heavy_construction`, `military_utility` |
| 02 | Retrain & eval Stage 1 OBB | ✅ `coarse_6cls_v3` (50 epochs บน L4): Val `mAP50=0.6598`, locked Test `mAP50=0.608`, `artillery_missile` test `0.273 → 0.325` |
| 03 | Stage 2 test split + imbalance upgrade | ✅ `species_convnext_tiny_v3.pt`: Val `Macro-F1=0.8394` (จาก `0.7252`), export CM ทั้ง `val`/`test` |
| 04 | Real-world video evaluation | ⚠️ Mixkit regression ผ่าน, armored FP 0/9; **Set B `heavy_construction` 0/9** (ถูกทำนายเป็น `military_utility/military_truck`) |
| 05 | README Inference-Only + HF release + Phase 3 report | ✅ อัปโหลด weights/eval artifacts ขึ้น Private HF repo ใหม่, เพิ่มหัวข้อ Inference-Only, อัปเดตเอกสารและ UI defaults |

---

## 2. Dataset v3

- **Test split lock:** ภาพ test เดิมของ Phase 2 ถูก lock ไว้ **470 / 470** (ตรวจด้วย image stem + pHash Hamming ≤ 4); ไม่มีภาพ test ใหม่ (`test_v3_new = 0`) ทำให้เทียบ v2 vs v3 บนข้อสอบชุดเดียวกันได้
- **ข้อมูลที่เพิ่ม:** KIIT-MiTA (artillery/missile/radar/MLRS) และ xView construction (excavator/bulldozer/crane/dump truck ฯลฯ) ผ่าน SAM2.1 `hbb2obb`
- **OBB class growth (v2 → v3):** `artillery_missile` 553 → 1,764 (+219%), `heavy_construction` 519 → 1,245 (+140%), `military_utility` 908 → 1,684 (+85%), `armored_vehicle` 4,998 → 5,629 (+13%)
- **Stage 2 crop growth:** `heavy_construction` train 20 → 666 (33.3×), val 11 → 81; `mlrs_sam` 209 → 998; `sph_artillery` 108 → 269

รายละเอียดเพิ่มเติม: `docs/reports/2026-12-14-phase3-ticket01-data-pipeline.md` (local-only — ไม่ได้ commit ตามที่ตกลงไว้)

---

## 3. Stage 1 OBB — `coarse_6cls_v3` vs `coarse_6cls_v2_mil`

### 3.1 Validation (best epoch 49/50)

| Metric | v2_mil | v3 | Δ |
| :--- | :---: | :---: | :---: |
| Precision | 0.7532 | 0.6932 | −0.0600 |
| Recall | 0.5762 | 0.6232 | **+0.0470** |
| mAP50 | 0.6508 | **0.6598** | +0.0090 |
| mAP50-95 | 0.3463 | 0.3469 | +0.0006 |

### 3.2 Locked Test (470 ภาพ — ชุดเดิมของ v2)

| Coarse class | v2 Test mAP50 | v3 Test mAP50 | หมายเหตุ |
| :--- | :---: | :---: | :--- |
| `civilian_light` | 0.9151 | 0.907 | ลดเล็กน้อย |
| `armored_vehicle` | 0.8901 | 0.892 | คงที่ |
| `military_utility` | 0.6990 | 0.688 | ลดเล็กน้อย |
| `civilian_heavy` | 0.6534 | 0.654 | คงที่ |
| `artillery_missile` | 0.2730 | **0.325** | **+0.052 / +19%** |
| `heavy_construction` | 0.2567 | 0.184 | ลดลงจาก domain shift (xView 0.3m GSD vs VEDAI/FAIR1M) |
| **Overall mAP50** | **0.6146** | **0.608** | −0.0066 |

**ข้อสังเกต:** `heavy_construction` ทำคะแนน val ดีขึ้นชัดเจน (`0.269 → 0.462`) แต่ locked test ลดลง เพราะภาพ test เดิมเป็นโดเมน VEDAI/FAIR1M ขณะที่ข้อมูลใหม่มาจาก xView (ภาพดาวเทียมความละเอียดต่ำ) — โมเดลเก่งขึ้นในโดเมนใหม่แต่ยังไม่ generalize กับ test เดิม ส่วน confusion ไปเป็นคลาสทหารอื่นเป็น 0%

![Stage 1 v3 locked test confusion matrix (normalized)](assets/2026-12-15-p3-s1-v3-test-cm.png)

---

## 4. Stage 2 Species — `species_convnext_tiny_v3.pt`

### 4.1 Overall metrics

| Metric | v2 | v3 | Δ |
| :--- | :---: | :---: | :---: |
| **Val Macro-F1** | 0.7252 | **0.8394** | **+0.1142 / +15.7%** |
| Val Balanced Accuracy | 71.48% | **83.10%** | +11.62 pts |
| Val Accuracy | 96.48% | 94.40% | −2.08 pts |

Accuracy ลดลงเล็กน้อยจากการที่โมเดลไม่ทาย `sedan` เกินจริงเหมือนเดิม แลกมากับ recall ของคลาสทหาร/ก่อสร้างที่เพิ่มขึ้นมาก

### 4.2 Validation recall (normalized CM)

`heavy_construction 94%` (จาก `F1=0.000` ใน v2), `sedan 97%`, `mbt_tank 92%`, `truck_cargo 89%`, `military_truck 83%`, `mlrs_sam 80%`, `mrap 76%`, `sph_artillery 54%`

### 4.3 Held-out Test (locked v2 test crops)

CM: `classifier_eval_test_cm.png` (recall ต่อคลาส; ตัวเลขในวงเล็บคือ support)

| Fine species | Test Recall | Support |
| :--- | :---: | :---: |
| `mbt_tank` | 95% | 124 |
| `sedan` | 94% | 1,294 |
| `truck_cargo` | 87% | 187 |
| `military_truck` | 84% | 38 |
| `mlrs_sam` | 67% | 6 |
| `mrap` | 62% | 8 |
| `sph_artillery` | 33% | 9 |
| `heavy_construction` | N/A | 0 |

**Overall test accuracy ≈ 92.5%** (คำนวณจาก per-class recall × support รวม 1,666 crops; CM เป็น normalized จึงประมาณได้เท่านี้) — **หมายเหตุ:** overall Macro-F1 บน `test` ไม่ได้ถูกบันทึกไว้ใน log/artifact ที่มีในเครื่อง; ตัวเลข test ที่ยืนยันได้คือ per-class recall จาก CM และ Confusion Matrix ที่ export ไว้

**ประเด็นสำคัญ:**
- `sph_artillery → mbt_tank` ยังเป็นคู่สับสนหลัก (56% บน test) ตามลักษณะป้อมปืน/ตัวถังที่คล้ายกัน
- `heavy_construction` ไม่มี support ใน test เลย เพราะ test set ถูก lock ที่ 470 ภาพเดิม — ต้องมี test set ของโดเมนใหม่ (xView/วิดีโอจริง) แยกต่างหากเพื่อวัดคลาสนี้อย่างเป็นธรรม

![Stage 2 held-out test confusion matrix (normalized)](assets/2026-12-15-p3-s2-v3-test-cm.png)

---

## 5. Real-World Video Evaluation (Ticket 04)

| ชุดคลิป | Tracks (CSV) | Coverage / Lock | Coarse (final) | ข้อสรุป |
| :--- | :---: | :---: | :--- | :--- |
| Set A — aerial military parade | 10 | 52.67% / lock 2/10 | `military_utility` 5, `civilian_light` 4, `civilian_heavy` 1 | พลาดขบวนรถทหารจำนวนมาก, lock 2 tracks ผิดทั้งคู่ (manual audit) |
| Set A — ground-level stress (1,200f) | 41 | 55.17% / lock 35/41 | `civilian_light` 23, `military_utility` 10, `artillery_missile` 8 | อยู่นอก domain; พบ FP บนอาคาร/เศษปูน/กลุ่มคน |
| Set B — heavy construction | 9 | 99.83% / lock 9/9 | **`military_utility` 9/9** | `heavy_construction` 0/9, armored FP 0/9 → **ไม่ผ่าน quality gate** |
| Mixkit highway regression | 36 | lock 34/36 | `civilian_light` 34, `civilian_heavy` 2 | 0 military/construction FP, 0 CSV tracks `<3` frames → **PASS** |

- ไม่มีการแก้ `configs/pipeline.yaml`; ทดลอง `detector.conf=0.20` แล้ว coverage ของ parade ดีขึ้น (52.7% → 84.2%) แต่ labels ยังผิด จึงไม่ adopt
- คง `voting.restrict_to_coarse: true` และ `output.min_track_frames: 3`
- Follow-up tuning (Stage 1 `heavy_construction ↔ military_utility`, dense-formation aerial frames, Stage 2 in-domain crops, config keys ที่ต้อง retest) บันทึกใน Ticket 04 §6.1

รายละเอียดทั้งหมด: [2026-12-15-phase3-ticket04-video-eval.md](2026-12-15-phase3-ticket04-video-eval.md)

---

## 6. Release — Phase 3 (Ticket 05)

### 6.1 Private HF Model Repo

สร้าง repo ใหม่ **`Pokzy/vehicle-detection-phase3-weights`** (private) โดยไม่ปนกับ weights ของ Phase 2:

| Path ใน repo | เนื้อหา |
| :--- | :--- |
| `obb/coarse_6cls_v3/best.pt` | Stage 1 weights (42.3 MB) |
| `obb/coarse_6cls_v3/results.csv`, `results.png`, `args.yaml` | Training curves / args |
| `obb/coarse_6cls_v3/eval_val/` | Val confusion matrices, PR/F1 curves, sample predictions |
| `obb/coarse_6cls_v3/eval_test/` | Locked test confusion matrices, PR/F1 curves, sample predictions |
| `classifier/species_convnext_tiny_v3.pt` | Stage 2 weights (111.4 MB) |
| `classifier/eval_val/confusion_matrix_normalized.png` | Stage 2 val CM |
| `classifier/eval_test/confusion_matrix_normalized.png` | Stage 2 held-out test CM |
| `README.md` | Model card (metrics, usage, limitations) |

**HF commit:** `6929375` (`6929375054817d03cf32db8e8fa4385c46daff5c`) — repo เป็น private, ตรวจ SHA-256 ของ weights ทั้งสองไฟล์ตรงกับไฟล์ในเครื่องแล้ว

### 6.2 README Inference-Only

- เพิ่มหัวข้อ **Inference-Only (No Training)** ใน `README.md`: ตารางไฟล์ weights ใน repo, ตัวอย่าง PowerShell (`hf_hub_download` → `vehicle-track track`), และ Colab snippet (`hf_hub_download` → `vehicle-track`) — ไม่ต้องเทรน
- เอกสารระบุ config ที่ใช้ (`detector.conf=0.35`, `imgsz=1024`, `classifier.interval_frames=5`, `voting.restrict_to_coarse=true`, `output.min_track_frames=3`)
- อัปเดต default ของ Gradio UI (`gradio_app.py`) ให้ชี้ Phase 3: local v3 weights, HF repo `Pokzy/vehicle-detection-phase3-weights`, ไฟล์ `obb/coarse_6cls_v3/best.pt` และ `classifier/species_convnext_tiny_v3.pt`

### 6.3 Tests / Stretch

- `python -m pytest -q -ra` → **39 passed, 1 skipped** (skip = directory symlink บน Windows)
- **Optional Stretch (ONNX FP16 + FPS/VRAM benchmark):** ไม่ได้ทำในรอบนี้ — ยังคงเป็นงานเสริมตาม Ticket 05

---

## 7. Acceptance Criteria (Ticket 05)

| เกณฑ์ | สถานะ | หลักฐาน |
| :--- | :---: | :--- |
| อัปโหลด weights + eval artifacts (`val`/`test`) ขึ้น Private HF | ✅ | repo `Pokzy/vehicle-detection-phase3-weights` (private) |
| `README.md` มี Inference-Only (CLI + Colab ผ่าน `hf_hub_download` + `vehicle-track`) | ✅ | หัวข้อ Inference-Only ใน README |
| อัปเดต daily log + report ด้วย Phase 2 vs Phase 3 (รวม Stage 2 held-out test และ Set A/B) | ✅ | รายงานฉบับนี้ + [daily log](../logs/2026-12-daily-progress.md) |
| *(Optional)* ONNX FP16 export + benchmark | ⏭️ ไม่ได้ทำ | งานเสริม |
| Commit & push ขึ้น `origin/main` (ไม่รวม `docs/notes/`) | ✅ | commit & push รอบปิด Phase 3 (ไม่ stage `docs/handoff/`, `docs/notes/`) |

---

## 8. ข้อจำกัดและงานถัดไป

1. **Set B (heavy construction) ยังไม่ผ่าน** — ต้อง retrain Stage 1/2 ด้วยใน-domain aerial video crops + hard negatives; คง `restrict_to_coarse: true` จนกว่าโมเดลจะดีขึ้น
2. **Stage 2 test ยังไม่มี support ของ `heavy_construction`** — ควรทำ test split ของโดเมนใหม่ (xView/วิดีโอจริง) แยกจาก locked test เดิม และไม่ใช้ข้อมูล train/val ปนกัน
3. **Ground-truth boxes/IDs ของคลิปจริงยังไม่มี** — ตัวเลข continuity/ID-switch/lock accuracy จึงเป็น heuristic + manual audit
4. **Config keys ที่ต้อง retest หลัง retrain:** `detector.conf` (0.20–0.35), `detector.imgsz` (1024→1280/SAHI), `detector.iou`, `classifier.interval_frames`, `classifier.min_sharpness`, `voting.min_votes`, `voting.ema_alpha`, `voting.confidence_threshold` — รายละเอียดใน Ticket 04 §6.1
5. **Stretch:** ONNX FP16 export + FPS/VRAM benchmark

---

## 9. Artifacts & ลิงก์

- Private HF Model: https://huggingface.co/Pokzy/vehicle-detection-phase3-weights
- Private HF Dataset (v3 tar): https://huggingface.co/datasets/Pokzy/vehicle-detection-obb-processed
- Ticket 04 report: [2026-12-15-phase3-ticket04-video-eval.md](2026-12-15-phase3-ticket04-video-eval.md)
- Ticket 01 report: `docs/reports/2026-12-14-phase3-ticket01-data-pipeline.md` (local-only — ไม่ได้ commit)
- Daily log: [2026-12-daily-progress.md](../logs/2026-12-daily-progress.md)
- Local evaluation outputs (ignored by Git): `VehicleDetection_Runs/track_out/t04/`, `runs/t04_eval/`
- Report figures: `docs/reports/assets/2026-12-15-p3-s1-v3-test-cm.png`, `docs/reports/assets/2026-12-15-p3-s2-v3-test-cm.png`

**Local-only note:** `docs/handoff/` และ `docs/notes/` ไม่ถูก commit/push ตาม AGENTS.md; `VehicleDetection_Runs/`, `runs/`, `vid/` ถูก ignore ใน Git
