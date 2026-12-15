# รายงานผล: Phase 3 Ticket 04 — Real-World Video Evaluation (v3)

**วันที่จัดทำ:** 15 ธันวาคม 2026

**สถานะ:** ประเมินเสร็จสิ้น ✅ — **แต่ Set B ไม่ผ่านเป้าหมายเชิงคุณภาพ**: `heavy_construction` ถูกทำนายเป็น `military_utility` / `military_truck` ทั้งหมด (0/9 tracks) แม้ FP ไปเป็น `armored_vehicle` จะเป็น 0% ก็ตาม (ดูข้อ 5)

**Weights ที่ใช้:**
- Stage 1 OBB: `VehicleDetection_Runs/obb/coarse_6cls_v3/weights/best.pt`
- Stage 2 Classifier: `VehicleDetection_Runs/classifier/species_convnext_tiny_v3.pt`

**Config:** `configs/pipeline.yaml` (ไม่มีการแก้ไข; `detector.conf=0.35`, `voting.min_votes=2`, `voting.restrict_to_coarse=true`, `output.min_track_frames=3`)

**Hardware:** NVIDIA GeForce RTX 3050 Laptop 6 GB, Python 3.10.11, Ultralytics 8.4.226, timm 1.0.32, torch 2.14.1+cu130

---

## 1. สรุปผล

| ชุดคลิป | ไฟล์ | เฟรมที่รัน | Tracks (CSV) | Locked | Coarse ที่ได้ (final) | ข้อสรุป |
| :--- | :--- | :---: | :---: | :---: | :--- | :--- |
| **Set A — Military (drone aerial)** | `vid/parade.mp4` | 469 (15.6 วิ @30fps) | 10 | 2 (20%) | `military_utility` 5, `civilian_light` 4, `civilian_heavy` 1 | Detector พลาดรถจำนวนมากในขบวน, มี FP บนเครื่องบินรบ/formation, lock 2 tracks ผิดทั้งคู่ (sedan) |
| **Set A — Military (ground-level, stress)** | Iran Military Parade (ตัด 1,200 เฟรม = 40 วิ) | 1,200 | 41 | 35 (85.4%) | `civilian_light` 23, `military_utility` 10, `artillery_missile` 8 | ภาพ ground-level อยู่นอก domain; พบ FP ชัดเจนบนอาคาร/เศษปูน/กลุ่มคน และ tank/APC ถูกเรียกว่า `military_truck` |
| **Set B — Heavy Construction** | `vid/3741-174188012.mp4` | 602 (20.1 วิ @29.97fps) | 9 | 9 (100%) | **`military_utility` 9 (100%)** | **`heavy_construction` = 0/9**, `armored_vehicle` = 0/9 (0%), แต่ 8/9 เป็นรถก่อสร้างจริงที่ถูกจัดเป็น `military_truck` + 1 van บนถนน |
| **Regression — Mixkit highway** | `vid/mixkit-highway-...-full-hd.mp4` | 339 (14.1 วิ @24fps) | 36 | 34 (94.4%) | `civilian_light` 34, `civilian_heavy` 2 | ผ่าน: 0 military/construction positives, 0 tracks ที่ `frame_count < 3` ใน CSV |

> **สรุปสั้น:** Regression ของพลเรือนไม่เสีย, ไม่มี FP ไปเป็น `armored_vehicle` (0/9) แต่โมเดล v3 **ยังตรวจจับ/จำแนกรถก่อสร้างหนักและขบวนรถทหารแบบ aerial ไม่ได้** — เป็นข้อจำกัดของโมเดล ไม่ใช่ค่าธรেশโฮลด์ที่ tune แล้วแก้ได้ (ดูข้อ 4)

---

## 2. วิธีรันและ Outputs

รันด้วย CLI เดียวกับที่ Gradio UI เรียกใช้ (`VideoPipeline` เดียวกัน):

```powershell
python -m vehicle_detection.cli track `
  --source <video.mp4> `
  --config configs/pipeline.yaml `
  --weights VehicleDetection_Runs/obb/coarse_6cls_v3/weights/best.pt `
  --classifier-backend timm `
  --classifier-weights VehicleDetection_Runs/classifier/species_convnext_tiny_v3.pt `
  --output-dir VehicleDetection_Runs/track_out/t04/<run-name>
```

Outputs (local, ไม่ tracked ใน Git):

| Run | `*_tracked.mp4` + `*_tracks_summary.csv` + `*_frame_detections.jsonl` |
| :--- | :--- |
| Set A aerial parade | `VehicleDetection_Runs/track_out/t04/setA_military_parade/` |
| Set A ground-level stress | `VehicleDetection_Runs/track_out/t04/setA_iran_parade_stress/` |
| Set B construction | `VehicleDetection_Runs/track_out/t04/setB_construction/` |
| Regression Mixkit | `VehicleDetection_Runs/track_out/t04/regression_mixkit/` |

**ข้อจำกัดของวิธีวัด:** คลิปทั้ง 4 ไม่มี ground-truth bounding box หรือ track ID; ค่า continuity มาจาก `frame_detections.jsonl` และการสุ่มตรวจ crop แบบ manual ไม่ได้คำนวณ mAP/F1. ค่า "ID-switch" เป็น heuristic (track ใหม่เริ่มภายใน ≤5 เฟรมหลัง track เก่าจบ, ขนาดใกล้กัน, center ใกล้กัน) จึงนับเป็น "candidate" ไม่ใช่ค่าจริง

---

## 3. รายละเอียดผลลัพธ์

### 3.1 Set A — `vid/parade.mp4` (aerial military parade)

- **Detection/coverage:** 321 detections, มี detection ใน 247/469 เฟรม (**52.67%** ของเฟรม)
- **Tracks:** 16 tracks ใน JSONL → กรองด้วย `min_track_frames=3` เหลือ **10 tracks** (6 short tracks ถูกกรอง); ความยาว track ที่ผ่าน filter: min 4, median 8.5, max 211 เฟรม
- **Coarse (final):** `military_utility` 5, `civilian_light` 4, `civilian_heavy` 1 — **ไม่มี `armored_vehicle`, `artillery_missile`, `heavy_construction` เลย** (ทั้งคลิปมีรถถัง/รถยิงขีปนาวุธ/รถบรรทุกทหารหนาแน่น)
- **Fine:** `(unlocked)` 8, `sedan` 2
- **Continuity / ID-switch:**
  - 9/16 tracks มี frame gap, max gap 51 เฟรม, รวม 150 เฟรมที่ขาด
  - 0 tracks ครอบคลุม ≥90% ของวิดีโอ; 1 track ยาว ≥50 เฟรม (ID 1)
  - Heuristic candidate **1 คู่**: ID 7 → ID 12 (gap 1 เฟรม, center dist 252 px, size ratio 1.10)
- **Temporal Voting:**
  - Locked 2/10 = **20%**; lock latency 5–69 เฟรม (median 37 เฟรม ≈ 1.23 วิ)
  - ทั้ง 2 track ที่ locked ได้ fine = `sedan` แต่ manual crop audit พบว่าเป็นรถบรรทุก/เครื่องบินรบ ไม่ใช่ sedan → **locked accuracy 0/2 (manual audit)**
- **Manual audit (top tracks):** พบ FP ชัดเจน เช่น ID 5 (fighter jet) → `civilian_light/sedan` locked, ID 6/17 (jets) → `civilian_light`/`military_utility`, ID 22 → box ใหญ่ครอบทั้ง formation; รถถัง/ขบวนส่วนใหญ่ไม่ถูกตรวจจับ

![Set A parade crop audit](assets/2026-12-15-t04-setA-parade-crops.jpg)

### 3.2 Set A — Iran Military Parade (supplemental ground-level stress, 1,200 เฟรมแรก)

- **Detection/coverage:** 2,567 detections, 662/1,200 เฟรม (55.17%)
- **Tracks:** 46 tracks ใน JSONL → 41 tracks ผ่าน filter (5 ถูกกรอง); ความยาว 3–238 เฟรม (median 29)
- **Coarse (final):** `civilian_light` 23, `military_utility` 10, `artillery_missile` 8; **ไม่มี `armored_vehicle`** (แม้ per-frame detections จะมี `armored_vehicle` 66 ครั้ง แต่ไม่เป็น label final ของ track ใด)
- **Fine:** `sedan` 22, `mlrs_sam` 7, `military_truck` 6, `(unlocked)` 6
- **Continuity / ID-switch:** 34/46 tracks มี gap, max gap 40 เฟรม, 2 heuristic candidates (ID 2→16, ID 37→44)
- **Temporal Voting:** Locked 35/41 = **85.4%**, lock latency median 5 เฟรม (max 37 เฟรม ≈ 1.23 วิ)
- **Manual audit (top 20 crops):** พบ FP ชัดเจน เช่น อาคาร/แนวหน้าร้าน → `mlrs_sam` 99% (ID 19), เศษดิน/กองหิน → `sedan` (ID 26/30/20), กลุ่มคน/ธง → `mlrs_sam` 99% (ID 63), รถถัง/APC → `military_truck` (ID 10/3/50)
- **สรุป Stress:** คลิปนี้เป็นภาพถ่ายระดับพื้น (ไม่ใช่ drone/top-down) จึงอยู่นอก domain ที่ฝึก; ผลลัพธ์ใช้ดูความเสี่ยง generalization เท่านั้น

![Set A Iran crop audit](assets/2026-12-15-t04-setA-iran-crops.jpg)

### 3.3 Set B — `vid/3741-174188012.mp4` (heavy construction site)

- **Detection/coverage:** 1,329 detections, 601/602 เฟรม (99.83%)
- **Tracks:** 9 tracks (ไม่มี track ถูกกรอง), ความยาว 8–575 เฟรม (median 33), 2 tracks ครอบคลุม ≥90% ของวิดีโอ
- **Coarse (final):** `military_utility` **9/9 (100%)** — `armored_vehicle` **0/9**, `heavy_construction` **0/9**
- **Fine:** `military_truck` 9/9, locked 9/9 = 100% (lock latency median 5 เฟรม ≈ 0.17 วิ)
- **FP rate ที่ขอ (heavy_construction → armored_vehicle):** **0/9 = 0.0%** (verified low/zero) แต่ **9/9 = 100% false military positives** ไปเป็น `military_utility/military_truck`
- **Manual audit:** crop ทั้ง 9 tracks เป็นรถในบริเวณก่อสร้าง (8/9 เป็นรถก่อสร้างหนัก เช่น dump truck, excavator, bulldozer, road roller, crane/loader; 1 track เป็น van สีขาวบนถนน) — ไม่มี `heavy_construction` เลย
- **Classifier probe (ไม่แก้ pipeline, ทดสอบ classifier ตรงบน crop 9 tracks):** top-1 เป็น `mbt_tank` 5 ครั้ง และ `mlrs_sam` 4 ครั้ง; `heavy_construction` ไม่เคยเป็น top-1 (prob สูงสุด ~0.044) → ถ้าปิด `restrict_to_coarse` จะเกิด FP ไปเป็น armored/artillery มากขึ้น **จึงต้องคง `restrict_to_coarse: true`**
- **Low-confidence probe:** รัน detector ที่ conf=0.05 บน 5 เฟรม พบว่าทุก prediction (7–13 กล่อง/เฟรม) ยังเป็น military_utility ทั้งหมด — ปัญหาคือโมเดลไม่รู้จักคลาสนี้ใน domain นี้ ไม่ใช่แค่ threshold

![Set B construction crop audit](assets/2026-12-15-t04-setB-construction-crops.jpg)

### 3.4 Regression — Mixkit highway aerial

- **Tracks:** 45 tracks ใน JSONL → 36 tracks ผ่าน `min_track_frames=3` (9 tracks ถูกกรอง); CSV มี `frame_count < 3` = **0**
- **Coarse (final):** `civilian_light` 34, `civilian_heavy` 2
- **Military/construction positives:** **0** (`armored_vehicle` / `artillery_missile` / `military_utility` / `heavy_construction` = 0)
- **Fine:** `sedan` 32, `truck_cargo` 2, `(unlocked)` 2; Locked 34/36 = 94.4%
- **Continuity:** 3 heuristic ID-switch candidates (ID 37→38, 52→54, 77→81) — เป็น characteristic ของ traffic เดิม ไม่ใช่การถอยจาก Phase 2 (Phase 2 รายงาน min frame_count=4 และ 0 military FP)
- **Manual crop spot-check:** 12 tracks ที่ยาวที่สุดเป็นรถยนต์/รถกระบะ/รถบรรทุกพลเรือนทั้งหมดตามที่ label — **ผ่าน regression**

---

## 4. Tuning ที่ทดลอง / ข้อสรุป

**ไม่มีการแก้ `configs/pipeline.yaml`** — ทดลองแล้วพบว่าไม่มี threshold ใดแก้ปัญหา class confusion ได้ และทุกการเปลี่ยนมีผลข้างเคียง:

| การทดลอง | Set A parade | Set B construction | Mixkit | ข้อสรุป |
| :--- | :--- | :--- | :--- | :--- |
| baseline `detector.conf=0.35` | 10 tracks, 52.7% frame coverage, lock 20% | 9 tracks ทั้งหมด `military_utility` | 0 military FP, 36 tracks | ค่าปัจจุบัน |
| `detector.conf=0.20` | 12 tracks, **84.2% coverage** (ดีขึ้น), lock 16.7% | 9 tracks ทั้งหมด `military_utility` (ไม่เปลี่ยน) | 0 military FP, 35 tracks | coverage ดีขึ้นแต่ labels ยังผิด; ไม่ adopt |
| `restrict_to_coarse=false` (probe) | — | classifier top-1 = `mbt_tank` 5 + `mlrs_sam` 4 → armored/artillery FP สูงขึ้น | — | คง `restrict_to_coarse: true` |

- **`min_votes` / `ema_alpha` / `min_sharpness`:** ลดค่าเหล่านี้จะทำให้ track สั้น lock เร็วขึ้น แต่ fine label หลายกลุ่มถูกกำหนดโดย coarse group อยู่แล้ว (เช่น `military_utility` → `military_truck` เท่านั้น) จึงไม่ได้เพิ่มความถูกต้องของ identity จริง; ไม่แก้
- **`min_track_frames`:** คง 3; ทุก run ให้ CSV tracks <3 = 0 ตามเงื่อนไข
- **Unit tests:** รัน `python -m pytest -q -ra` → **39 passed, 1 skipped** (skip = directory symlink บน Windows) — ไม่มี test ถดถอย

**ข้อค้นพบเชิงโครงสร้าง:** เมื่อ `restrict_to_coarse=true` และ classifier มี 8 active classes การ vote ภายใน coarse group ส่วนใหญ่เหลือ candidate ตัวเดียว ทำให้ `species_conf=1.0` และ lock หลัง 2 votes เสมอ — "lock rate" จึงไม่ใช่หลักฐานว่า label ถูกต้อง ต้องตรวจ coarse detection เทียบ crop จริง (ตามที่ทำในข้อ 3)

---

## 5. Acceptance Criteria — สถานะ

| เกณฑ์ | สถานะ | หลักฐาน |
| :--- | :---: | :--- |
| Set A: `*_tracked.mp4` + `*_tracks_summary.csv`; continuity, ID-switch, Temporal Voting lock accuracy documented | ✅ | Outputs ครบ 2 คลิป (aerial + ground stress); ตัวเลขและ manual audit ในข้อ 3.1–3.2 |
| Set B: outputs generated; FP rate of `heavy_construction` misclassified as `armored_vehicle` quantified and verified low/zero | ⚠️ **ผ่านเฉพาะ armored FP (0/9)** | Outputs ครบ; **แต่ 0/9 heavy_construction และ 9/9 ถูกทำนายเป็น military_utility/military_truck** — เป้าหมาย "excavators/bulldozers/cranes → heavy_construction" **ไม่ผ่าน** ต้องแก้โมเดลก่อน |
| Regression Mixkit: 0 false military positives, `frame_count < 3 = 0` | ✅ | 0 military/construction tracks; CSV tracks <3 = 0; manual spot-check ผ่าน |
| Tuning backed by unit tests (`pytest` 100%) | ✅ (ไม่มี tuning) | ไม่ได้แก้ config; pytest 39 passed, 1 skipped |

---

## 6. ข้อเสนอแนะ / งานต่อไป

1. **เปิด ticket ใหม่สำหรับปรับปรุง Stage 1**ด้วยข้อมูลวิดีโอ aerial จริงของรถก่อสร้างหนัก (excavator/bulldozer/dump truck/crane) และขบวนรถทหารแบบ aerial; เพิ่ม hard negatives สำหรับเครื่องบินรบและ formation ที่กล่องครอบหลายคัน
2. **ตรวจ classifier บน crop รถก่อสร้างขนาดใหญ่**: v3 ยังให้ `mbt_tank`/`mlrs_sam` เมื่อไม่ restrict — ต้อง augment/retrain Stage 2 ด้วย crop จากวิดีโอจริงหรือ dataset ที่ scale ใกล้เคียง
3. คง `restrict_to_coarse: true` ไว้จนกว่า Stage 1/2 จะแม่นยำขึ้น เพื่อกัน FP ไปเป็น armored/artillery
4. เก็บคลิปประเมิน เพิ่มเติมทั้ง aerial military (light/medium vehicle density) และ construction site หลายมุม; หลีกเลี่ยง ground-level parade ในการสรุป accuracy หลัก (ใช้เป็น stress test เท่านั้น)
5. พิจารณาลด `detector.conf` เฉพาะกรณี dense formation หลังมี ground truth ชุดใหม่ (ผลเบื้องต้นที่ conf 0.20 เพิ่ม coverage 52.7% → 84.2% แต่ยัง mislabel เหมือนเดิม)

### 6.1 Follow-up Tuning Notes — ต้อง tune ตรงไหนเพิ่ม (บันทึก 2026-12-15)

**ต้องแก้ที่โมเดล/ข้อมูลก่อน (ไม่ใช่ config):**
- **Stage 1 OBB:** `heavy_construction` ↔ `military_utility` confusion (Set B 9/9 → `military_utility`, 0/9 `heavy_construction`); เพิ่ม in-domain aerial video crops ของรถก่อสร้างหนัก + hard negatives (military truck / tank / aircraft / formation) และ balance xView satellite crops กับ high-res video crops
- **Stage 1 recall:** `parade.mp4` พลาดรถถัง/รถยิงขีปนาวุธ/รถบรรทุกทหารจำนวนมาก → เพิ่ม dense-formation aerial frames + hard negatives เครื่องบินรบ
- **Stage 2 classifier:** บน construction crops top-1 = `mbt_tank`/`mlrs_sam`; `heavy_construction` max prob ~0.044 → retrain ด้วย crop in-domain; ตรวจ active classes/`MIN_TRAIN_SAMPLES` (8 active classes ทำให้หลาย coarse group เหลือ fine candidate เดียว)

| Config key | ค่าปัจจุบัน | สถานะ/สิ่งที่ต้อง tune |
| :--- | :---: | :--- |
| `detector.conf` | `0.35` | คงไว้; retest 0.20–0.35 หลัง retrain (`0.20`: coverage 52.7→84.2% แต่ label ยังผิด) |
| `detector.imgsz` | `1024` | test `1280` / `detector.mode: sahi` สำหรับ dense aerial (ยังไม่ทดสอบ; ระวัง VRAM 6GB) |
| `detector.iou` | `0.45` | test NMS/IoU สำหรับรถจอดชิดกันใน formation (ยังไม่ทดสอบ) |
| `classifier.interval_frames` | `5` | revisit หลัง Stage 2 retrain; ปัจจุบัน tune ได้แค่ lock coverage |
| `classifier.min_sharpness` | `15.0` | revisit ควบคู่กับ interval/min_votes (Set A lock 20%, valid tracks median 8.5 frames) |
| `voting.min_votes` | `2` | อย่าลดก่อน retrain — จะได้ lock เพิ่มแต่ accuracy ไม่ดีขึ้น |
| `voting.ema_alpha` | `0.35` | tune หลัง Stage 2 มี multi-class voting จริง |
| `voting.confidence_threshold` | `0.55` | tune หลัง classifier calibrate บนคลิปจริง |
| `voting.restrict_to_coarse` | `true` | **ห้ามปิดตอนนี้** — probe ไม่ restrict ให้ `mbt_tank` 5 + `mlrs_sam` 4 บน Set B crops → armored/artillery FP |
| `output.min_track_frames` | `3` | คงไว้; Mixkit regression ผ่าน (0 CSV tracks <3 frames) |

**Evaluation prerequisite:** ต้องมี ground-truth boxes/IDs ของคลิปจริงเพื่อวัด mAP/ID-switch/lock accuracy จริง และแยกคลิป train/val ออกจาก eval (กัน leakage)

---

## 7. Artifacts

- Output videos/CSV/JSONL: `VehicleDetection_Runs/track_out/t04/` (local, ignored by Git)
- Metric JSON/TXT + analysis scripts: `runs/t04_eval/` (local, ignored by Git)
  - `analyze_tracks.py`, `make_track_crops.py`, `run_conf_experiment.py`
  - `setA_military_parade.json`, `setB_construction.json`, `regression_mixkit.json`, `setA_iran_parade_stress.json`
  - `conf020_*.json` (tuning experiment)
- Audit images (คัดลอกเข้า repo): `docs/reports/assets/2026-12-15-t04-setA-parade-crops.jpg`, `docs/reports/assets/2026-12-15-t04-setA-iran-crops.jpg`, `docs/reports/assets/2026-12-15-t04-setB-construction-crops.jpg`

**Local-only note:** `docs/handoff/` ไม่ถูก commit/push ตาม AGENTS.md; `VehicleDetection_Runs/`, `runs/`, `vid/` ถูก ignore ใน Git
