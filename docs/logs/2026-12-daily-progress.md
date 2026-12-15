# แผนงานและบันทึกความคืบหน้ารายวัน (Daily Progress & Log) — ธันวาคม 2026

**โปรเจกต์:** `VehicleDetection` (Drone-View Civilian & Military Vehicle OBB Detection, Tracking & Species Classification)  
**ช่วงเวลา:** 8 – 31 ธันวาคม 2026  
**จังหวะการทำงาน (Cadence):**
* **จันทร์ – พฤหัสบดี:** งานหลัก (`Core`)
* **ศุกร์:** วันกันชน (`Buffer / Catch-up Day`) สำหรับเคลียร์งานค้างจากงานแทรก หรือหยิบงานเสริม (`Stretch`) มาทำ
* **เสาร์ – อาทิตย์ & วันหยุดนักขัตฤกษ์:** พักผ่อน / ยืดหยุ่นตามสะดวก

**สัญลักษณ์สถานะ:** `✅ เสร็จสิ้น` | `🔄 กำลังดำเนินการ` | `📋 แผนงาน` | `🛡️ Buffer Day` | `⏸️ เลื่อน (มีงานแทรก)` | `⏭️ ข้าม/ตัดออก`

---

## 1. การจัดลำดับความสำคัญ (Core vs. Stretch)

> [!TIP]
> **กฎรับมือเมื่อมีงานเร่ง/งานแทรกเข้ามา:** ให้ปกป้องงานกลุ่ม **Core** เป็นหลัก และสามารถตัดหรือเลื่อนงานกลุ่ม **Stretch** ออกไปได้ทันทีโดยไม่กระทบเป้าหมายหลักของเดือน

| ระดับความสำคัญ | ขอบเขตงานในเดือนธันวาคม 2026 |
| :--- | :--- |
| **🎯 Core (Must-Have)** | 1. พัฒนา Package สถาปัตยกรรม 2-Level OBB + BoT-SORT CMC + Colab Workbench + เทรน **Phase 1 Civilian Baseline (VEDAI)** (`✅`)<br>2. ปรับจูน Tracking/Voting (`P2 Hardening`), ตั้งค่า **GitHub Repo**, จัดทำเอกสาร Baseline Report และสร้าง **Colab-First Multi-Source OBB Data Pipeline** (ปรับ Taxonomy 6 คลาสสมดุล + SAM `hbb2obb` + pHash Dedup + Visual QC + Private HF Archive) (`✅`)<br>3. รัน Pull + Inspect + SAM `hbb2obb` + Assemble ชุดข้อมูล 5 แหล่งที่ใช้งานได้บน Colab GPU + สำรองขึ้น Private HF Dataset (`✅`)<br>4. เทรน **Phase 2 YOLO11-OBB (ครบ 6 คลาสสมดุล)** บน Colab L4 (50 Epochs + `close_mosaic=10`) (`✅`)<br>5. สกัด Upright Rotated Crops (128×128) จาก `fine_labels_manifest.jsonl` + เทรน **Fine-Grained Species Classifier** (`ConvNeXt-Tiny`) แทน `mock` (`✅`)<br>6. ทดสอบ End-to-End Video Tracking ด้วยโมเดลจริงทั้ง 2 ด่าน, อัปโหลด Weights ขึ้น **Hugging Face Hub** และสรุปรายงาน Phase 2 (`✅`) |
| **✨ Stretch (Nice-to-Have)** | • Export ONNX FP16 (Cell 3.2) + ทำตาราง Benchmark ความเร็ว (FPS / Latency / VRAM)<br>• ทดลอง SAHI / Tiled Inference สำหรับฟุตเทจโดรนบินสูงมาก<br>• เปรียบเทียบ Classifier Backbone (`convnext_tiny` vs `efficientnet_b0`)<br>• สร้าง Local Web Demo สำหรับอัปโหลดวิดีโอ/ภาพทดสอบบนเครื่อง<br>• เชื่อมต่อ Telemetry CSV / Geo-estimation Plugin เบื้องต้น |

---

## 2. ตารางแผนงานรายสัปดาห์และรายวัน (Master Schedule)

### 🔹 Week 2 (8 – 11 ธ.ค.): Phase 1 Baseline, P2 Hardening & Military Dataset Sourcing
> [!TIP]
> **เกณฑ์คัดกรอง Dataset รถทหาร (บทเรียนจากการ Audit วันที่ 8 ธ.ค.):**
> * ต้องเป็นภาพ **มุมมองทางอากาศ/โดรน (Top-down / Oblique)** และ Label รูปแบบ **OBB 9 คอลัมน์** (`yolov8-obb` / DOTA / FAIR1M) — ห้ามใช้ 5-col HBB หรือภาพระดับสายตาปนใน Detector
> * ตรวจสอบ `data.yaml` ก่อนเสมอว่าเป็น **ยานพาหนะภาคพื้นดิน** (`tank`, `apc`, `ifv`, `armored`, `artillery`, `military_truck`, `humvee`) ไม่ใช่เครื่องบิน/โดรน

| วันที่ | วัน | ประเภท | แผนงานประจำวัน | ผลลัพธ์ที่คาดหวัง (Deliverables) | สถานะ |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **08 ธ.ค.** | อ. | Core | Phase 1 VEDAI Baseline (`mAP50=0.853`), Mixkit Video Tracking, P2 Hardening, Push GitHub, และสร้าง **Colab-First Multi-Source OBB Pipeline** (6 คลาสสมดุล + SAM `hbb2obb` + Missing-Label Guard + pHash Dedup + Seeded Cap + Visual QC + Private HF Archive, 18/18 Tests) | [2026-12-08-vehicle-detection-baseline-report.md](../reports/2026-12-08-vehicle-detection-baseline-report.md), `configs/datasets.yaml`, 5 Data Pipeline Modules, Colab Workbench v2, GitHub Repo | ✅ |
| **09 ธ.ค.** | พ. | Core | รัน Colab Cell `1.1` → `2.1` (Pull 5 แหล่ง) → `2.2` (Inspection Report) → `2.3` (SAM `hbb2obb`) → `2.4` (Assemble + Visual QC Grid + Stage 2 Crops) → `2.5` (Upload `processed_obb.tar` ขึ้น Private HF Dataset) + Re-verify P2 บนคลิป Mixkit | `inspection_report.json`, `visual_qc_grid.jpg`, `processed_obb.tar` บน Private HF Dataset, ผล Mixkit P2 Verified | ✅ |
| **10 ธ.ค.** | พฤ. | Core *(เสร็จก่อนแผน)* | ปิด Phase 2 ครบวงจรบน Colab L4: Resume Stage 1 OBB `coarse_6cls_v2_mil` (Ep 28→50), Eval `val` & `test` รายคลาส, เทรน Stage 2 `ConvNeXt-Tiny` (25 Ep), ทดสอบ Real 2-Stage Video Tracking และอัปโหลด Weights ขึ้น Private HF Hub | `best.pt` (`42.3 MB`), `species_convnext_tiny.pt` (`111.4 MB`), `eval_{val,test}`, HF Model Repo `Pokzy/vehicle-detection-phase2-weights`, อัปเดต Report | ✅ |
| **11 ธ.ค.** | ศ. | 🛡️ Buffer | เคลียร์งานค้าง + ทดสอบดึงและ Map Dataset รถทหารใน Cell 2.2 + 2.4 พร้อมเช็ก `[AUDIT]` ครบ 6 คลาส (`unmatched_imgs=0`, `bad_cols={}`) | Dataset 6 คลาสพร้อมเทรนบน `/content/data` + Mapping Profile ผ่าน Audit | 📋 |

---

### 🔹 Week 3 (14 – 18 ธ.ค.): Phase 2 Full 6-Class OBB Training & Species Classifier
| วันที่ | วัน | ประเภท | แผนงานประจำวัน | ผลลัพธ์ที่คาดหวัง (Deliverables) | สถานะ |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **14 ธ.ค.** | จ. | Core | Local Gradio UI (`vehicle-ui`), Stage-2 Batching, GPU/UI E2E Verification และเตรียมโค้ด/เทสต์ **Phase 3 Ticket 01** (v2 Test Lock 470 + `KIIT-MiTA` & `xView` Construction) | `gradio_app.py`, `select_yolo_subset.py`, Test Lock, 38/38 Tests | ✅ |
| **15 ธ.ค.** | อ. | Core | ปิด **Phase 3 Tickets 01–05**: Dataset v3 + Stage 1/2 v3 (`Macro-F1=0.8394`, `heavy_construction` Val Recall `94%`), real-video eval, Private HF release (repo v3 + README Inference-Only + final report) | `processed_obb_v3.tar`, `coarse_6cls_v3/best.pt`, `species_convnext_tiny_v3.pt`, CM `val`/`test`, HF repo `Pokzy/vehicle-detection-phase3-weights`, [Phase 3 final report](../reports/2026-12-15-phase3-final-report.md), 39 passed / 1 skipped | ✅ |
| **16 ธ.ค.** | พ. | Core | รัน `extract_rotated_crops.py` สกัด Upright Crops (128×128) จาก Dataset 6 คลาส + ผนวก Kaggle Military ImageFolder (เฉพาะมุมที่ใช้ได้) | โฟลเดอร์ `/content/data/classifier_crops/{train,val}` ครบ 16 สายพันธุ์ (หรือตามคลาสที่มี) | 📋 |
| **17 ธ.ค.** | พฤ. | Core | เทรน **Fine-Grained Species Classifier** (`ConvNeXt-Tiny` ใน Cell 4.1) + ตรวจสอบ Val Acc & Checkpoint `classes` | `species_convnext_tiny.pt` เซฟลง Drive พร้อมใช้งานจริง | 📋 |
| **18 ธ.ค.** | ศ. | 🛡️ Buffer | เก็บตกงานเทรน/คลีนข้อมูลที่เลื่อนจากงานแทรก *(Stretch: เทรน `efficientnet_b0` เทียบความเร็ว/ความแม่นยำ)* | โมเดลทั้ง 2 ด่านพร้อมเข้าสู่ขั้นทดสอบวิดีโอจริง | 📋 |

---

### 🔹 Week 4 (21 – 25 ธ.ค.): Full-Pipeline Video Tracking, Tuning & Hugging Face Release
| วันที่ | วัน | ประเภท | แผนงานประจำวัน | ผลลัพธ์ที่คาดหวัง (Deliverables) | สถานะ |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **21 ธ.ค.** | จ. | Core | เตรียมคลิปวิดีโอโดรนทดสอบ (พลเรือน + รถทหาร/รถหนัก) + รัน End-to-End Tracking ด้วยโมเดลจริงทั้ง 2 ด่าน (`best.pt` + `species_convnext_tiny.pt`) | `*_tracked.mp4` + `*_tracks_summary.csv` + `*_frame_detections.jsonl` | 📋 |
| **22 ธ.ค.** | อ. | Core | ปรับจูนพารามิเตอร์ Tracking & Temporal Voting (`conf`, `ema_alpha`, `min_votes`, `min_sharpness`, `min_track_frames`) ให้เหมาะกับฟุตเทจจริง | ค่า Config ที่นิ่ง ลด ID Switch และป้ายชื่อไม่กะพริบ | 📋 |
| **23 ธ.ค.** | พ. | Core | ทดสอบ Edge Cases (รถวิ่งสวนกัน, โดรนหมุน yaw เร็ว, รถก่อสร้างเทียบรถถัง) + อัปเดต Unit Tests ครอบคลุมเคสใหม่ | Unit Tests ผ่าน 100% + บันทึก Edge Cases | 📋 |
| **24 ธ.ค.** | พฤ. | Core | อัปโหลด `best.pt` + `species_convnext_tiny.pt` + Model Card ขึ้น **Hugging Face Hub (Private)** และปรับ Colab ให้โหลดผ่าน `hf_hub_download` *(Stretch: Export ONNX FP16 + Benchmark FPS)* | Hugging Face Model Repo + Colab Inference-Only Flow | 📋 |
| **25 ธ.ค.** | ศ. | 🛡️ Buffer | เคลียร์งานค้างทั้งหมดก่อนเข้าสู่สัปดาห์สรุปผล | ระบบและ Repo พร้อมทำรายงานและ Demo | 📋 |

---

### 🔹 Week 5 (28 – 31 ธ.ค.): Phase 2 Report, Demo & Monthly Wrap-up
| วันที่ | วัน | ประเภท | แผนงานประจำวัน | ผลลัพธ์ที่คาดหวัง (Deliverables) | สถานะ |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **28 ธ.ค.** | จ. | Core | จัดทำรายงานผลการทดลอง Phase 2 (เปรียบเทียบ Phase 1 Baseline vs Phase 2 Full 6-Class + Classifier + เฟรมตัวอย่างจริง) | `docs/reports/2026-12-28-vehicle-detection-phase2-report.md` | 📋 |
| **29 ธ.ค.** | อ. | Core | อัปเดต [README.md](../../README.md) พร้อมคู่มือรัน Inference-Only และลิงก์ Hugging Face Weights *(Stretch: Local Web Demo)* | `README.md` ฉบับสมบูรณ์ + Demo พร้อมนำเสนอ | 📋 |
| **30 ธ.ค.** | พ. | Core | สรุป Monthly Progress ประจำเดือนธันวาคม, บันทึก Lessons Learned และวาง Roadmap เดือนมกราคม 2027 | ส่วนสรุปปิดเดือน (Monthly Summary) | 📋 |
| **31 ธ.ค.** | พฤ. | 🏖️ วันหยุด | วันสิ้นปี | — | — |

---

## 3. บันทึกความคืบหน้ารายวัน (Daily Log Entries)

### 📅 2026-12-15 (วันอังคาร, ภาคค่ำ — ต่อ) — Phase 3 Ticket 05: README Inference-Only, Private HF Release & Phase 3 Final Report

* **สถานะ:** ✅ เสร็จสิ้น — ปิด Phase 3 ครบ Tickets 01–05
* **งานที่ทำสำเร็จ (Done):**
  * สร้าง **Private HF Model Repo ใหม่** `Pokzy/vehicle-detection-phase3-weights` และอัปโหลด Stage 1 `obb/coarse_6cls_v3/best.pt` (42.3 MB) + `results.csv`/`results.png`/`args.yaml` + `eval_val/`/`eval_test/`, Stage 2 `classifier/species_convnext_tiny_v3.pt` (111.4 MB) + `eval_val`/`eval_test` CM, พร้อม Model Card
  * เพิ่มหัวข้อ **Inference-Only (No Training)** ใน [README.md](../../README.md): ตารางไฟล์ใน repo, ตัวอย่าง PowerShell และ Colab (`hf_hub_download` → `vehicle-track`) โดยไม่ต้องเทรน
  * อัปเดต default ของ Gradio UI (`gradio_app.py`) ให้ใช้ local weights v3, HF repo `Pokzy/vehicle-detection-phase3-weights`, ไฟล์ `obb/coarse_6cls_v3/best.pt` และ `classifier/species_convnext_tiny_v3.pt`
  * เขียนรายงานสรุป Phase 3 ใหม่ ([2026-12-15-phase3-final-report.md](../reports/2026-12-15-phase3-final-report.md)) และอัปเดตเอกสาร/ ticket (handoff local-only)
* **ผลลัพธ์ / ตัวชี้วัด (Metrics & Artifacts):**
  * **HF Model Repo:** `Pokzy/vehicle-detection-phase3-weights` (private, 33 ไฟล์รวม `.gitattributes` ≈ 163.9 MB; HF commit `6929375`) — SHA-256 ของ weights v3 ทั้งสองไฟล์ตรงกับไฟล์ในเครื่อง
  * **Unit tests:** `python -m pytest -q -ra` → **39 passed, 1 skipped** (skip = directory symlink บน Windows)
  * **Optional Stretch (ONNX FP16 + FPS/VRAM benchmark):** ไม่ได้ทำในรอบนี้
  * **Git:** commit & push ขึ้น `origin/main` (ไม่ stage `docs/handoff/`, `docs/notes/`)
* **ข้อสังเกต / ประเด็นที่พบ (Notes):**
  * Release แยก repo ต่อ Phase ทำให้ weights v3 ไม่ปนกับ v2 (repo เดิม `Pokzy/vehicle-detection-phase2-weights` ยังคงอยู่)
  * ข้อจำกัดคุณภาพของ v3 (Set B `heavy_construction` 0/9) ยังคงอยู่และบันทึก follow-up tuning ไว้ใน Ticket 04 §6.1
* **แผนสำหรับขั้นถัดไป (Next Steps):**
  * เปิด ticket ใหม่สำหรับ retrain Stage 1/2 ด้วย in-domain aerial video crops (รถก่อสร้างหนัก + dense formation) และ hard negatives
  * วางแผน ONNX FP16 export + benchmark และสร้าง test set ของโดเมนใหม่สำหรับ `heavy_construction`
* **รายงานฉบับเต็ม:** [2026-12-15-phase3-final-report.md](../reports/2026-12-15-phase3-final-report.md)

---

### 📅 2026-12-15 (วันอังคาร, ภาคค่ำ) — Phase 3 Ticket 04: Real-World Video Evaluation (v3)

* **สถานะ:** ✅ ประเมินเสร็จสิ้น — ⚠️ **Set B quality gate ไม่ผ่าน** (`heavy_construction` = 0/9, ทั้งหมดถูกทำนายเป็น `military_utility/military_truck`; armored FP = 0/9)
* **งานที่ทำสำเร็จ (Done):**
  * รัน Real 2-Stage Tracking ด้วย weights v3 (`coarse_6cls_v3/weights/best.pt` + `species_convnext_tiny_v3.pt`) บน RTX 3050 6GB ผ่าน CLI (`vehicle_detection.cli track`; pipeline เดียวกับ Gradio UI) และบันทึก outputs ลง `VehicleDetection_Runs/track_out/t04/`
  * Set A (aerial `parade.mp4` 469 เฟรม + ground-level Iran parade 1,200 เฟรม stress), Set B (`3741-174188012.mp4` 602 เฟรม), Regression Mixkit highway (`339` เฟรม)
  * สร้าง analysis scripts (`analyze_tracks.py`, `make_track_crops.py`, `run_conf_experiment.py`) และ manual crop audit ของทุกชุด; ทดลอง tuning `detector.conf=0.20` และ probe `restrict_to_coarse=false` โดยไม่แก้ `configs/pipeline.yaml`
* **ผลลัพธ์ / ตัวชี้วัด (Metrics & Artifacts):**
  * **Set A aerial parade:** 10 tracks (6 filtered <3 frames), lock 2/10 (20%), frame coverage 52.67%; coarse final = `military_utility` 5 + `civilian_light` 4 + `civilian_heavy` 1 (ไม่มี armor/artillery/construction); locked 2 tracks เป็น `sedan` แต่ manual audit ผิดทั้งคู่ (truck / fighter jet); 1 heuristic ID-switch candidate (ID 7→12)
  * **Set A Iran ground-level stress (1,200 frames):** 41 tracks, lock 35/41 (85.4%), coverage 55.17%; coarse `civilian_light` 23 + `military_utility` 10 + `artillery_missile` 8; manual audit พบ FP บนอาคาร/เศษปูน/กลุ่มคน และ tank/APC ถูกเรียกว่า `military_truck`
  * **Set B construction (`3741-174188012.mp4`):** 9 tracks, lock 9/9; **`military_utility` 9/9 (`military_truck`)**, `heavy_construction` 0/9, `armored_vehicle` 0/9 → armored FP **0%** แต่ heavy construction recognition **0%**; manual audit = 8/9 รถก่อสร้างหนัก + 1 van ถนน; classifier probe ไม่ restrict = `mbt_tank` 5 / `mlrs_sam` 4
  * **Regression Mixkit:** 36 tracks (45 raw, 9 filtered), lock 34/36 (94.4%); `civilian_light` 34 + `civilian_heavy` 2; 0 military/construction positives; CSV tracks <3 = 0 → PASS
  * **Tuning:** `detector.conf 0.20` เพิ่ม parade coverage 52.67%→84.22% (12 tracks) แต่ labels ยังผิด; Set B ไม่เปลี่ยน (9/9 military_utility); Mixkit ยัง 0 military FP → ไม่ adopt, คง config เดิม
  * **Unit tests:** `39 passed, 1 skipped` (`python -m pytest -q -ra`; skip = directory symlink บน Windows)
* **ข้อสังเกต / ประเด็นที่พบ (Notes):**
  * `restrict_to_coarse=true` + classifier 8 active classes ทำให้ fine label หลายกลุ่มถูกกำหนดจาก coarse โดยตรง (species_conf=1.0, lock หลัง 2 votes) → lock rate ไม่ใช่หลักฐานของ accuracy จริง
  * สาเหตุหลักของ Set A/B คือ domain gap/recall: detector ไม่รู้จักรถก่อสร้างขนาดใหญ่และพลาดขบวนรถทหาร aerial จำนวนมาก; ไม่ใช่ค่า threshold ที่ tune แล้วแก้ได้
  * **Follow-up tuning (บันทึกไว้ใน Ticket 04 + รายงานแล้ว):** ต้อง retrain Stage 1 (`heavy_construction` ↔ `military_utility` + dense formation) และ Stage 2 classifier ด้วย crop in-domain; config ที่ต้อง retest หลัง retrain = `detector.conf` (0.20–0.35), `detector.imgsz` (1024→1280/SAHI), `detector.iou`, `classifier.interval_frames`, `classifier.min_sharpness`, `voting.min_votes`, `voting.ema_alpha`, `voting.confidence_threshold`; **คง** `voting.restrict_to_coarse: true` และ `output.min_track_frames: 3`
* **แผนสำหรับขั้นถัดไป (Next Steps):**
  * เปิด ticket ใหม่: retrain Stage 1/2 ด้วย crop วิดีโอ aerial รถก่อสร้างจริง + hard negatives (เครื่องบินรบ/formation); คง `restrict_to_coarse: true` จนกว่าโมเดลจะดีขึ้น
  * **Ticket 05:** อัปโหลด weights v3 + eval artifacts ขึ้น Private HF Hub, อัปเดต README (Inference-Only) และสรุปรายงาน Phase 3
* **รายงานฉบับเต็ม:** [2026-12-15-phase3-ticket04-video-eval.md](../reports/2026-12-15-phase3-ticket04-video-eval.md)

---

### 📅 2026-12-15 (วันอังคาร) — ปิด Phase 3 Tickets 01–03: Dataset v3 (`470` Locked Test), Stage 1 `coarse_6cls_v3` & Stage 2 `ConvNeXt-Tiny` v3
* **สถานะ:** ✅ เสร็จสิ้น (ปิด Ticket `01`, `02`, `03` ครบทุกขั้นตอน — Ticket `04` ดำเนินการต่อในช่วงค่ำ ดูบันทึกด้านบน; Ticket `05` ยังรอ)
* **งานที่ทำสำเร็จ (Done):**
  * **Git & Notebook Hardening:** ตรวจ quality ของ [colab_workbench.ipynb](../../notebooks/colab_workbench.ipynb), แก้ Cell `2.1b` rerun edge case + Cell `2.4` fail-fast gate (`824908c`), เพิ่ม unit test ยืนยัน zero image-stem overlap ข้าม `train/val/test` ใน [test_data_pipeline.py](../../tests/test_data_pipeline.py), และอัปเกรด Cell `1.1`, `2.1` (Fast-Pull v3), `3.1`–`3.2` (v2 vs v3 delta), `4.1` (imbalance upgrade + `val`/`test` CM PNGs) (`2ba0a76`, push ขึ้น `origin/main` ครบ)
  * **Ticket 01 (Dataset v3 บน Colab L4):** รัน Cell `2.1`–`2.5` ครบวงจร — ล็อก v2 test split ครบ **470 / 470**, รัน SAM2.1 (`sam2.1_l`) แปลง `KIIT-MiTA` + `xView construction`, ตรวจ Visual QC และอัปโหลด `processed_obb_v3.tar` ขึ้น Private HF Dataset (`Pokzy/vehicle-detection-obb-processed`)
  * **Ticket 02 (Stage 1 OBB `coarse_6cls_v3` บน Colab L4):** เทรน `yolo11m-obb` (`imgsz=1024`, `batch=16`, `50/50 epochs`, `close_mosaic=10`, `5.92 ชม.`) และรัน Cell `3.2` ประเมินทั้ง `val` และ locked `test` พร้อมซิงก์ผลลง `VehicleDetection_Runs/obb/coarse_6cls_v3*`
  * **Ticket 03 (Stage 2 `ConvNeXt-Tiny` v3 บน Colab L4):** เทรน 25 epochs ด้วย `SAMPLER_POWER=0.75` + class-weighted `CrossEntropyLoss` (`LOSS_WEIGHT_POWER=0.25`, `label_smoothing=0.05`) + `RandomAffine`, ประเมิน Best Macro-F1 checkpoint บนทั้ง `val` และ held-out `test` และเซฟ `species_convnext_tiny_v3.pt` + `classifier_eval_{val,test}_cm.png` ลง `VehicleDetection_Runs/classifier/`
  * **Docs:** อัปเดต [how-it-works-simple.md](../notes/how-it-works-simple.md) (local-only) ให้ครอบคลุมแหล่งข้อมูลและฟีเจอร์ล่าสุด
* **ผลลัพธ์ / ตัวชี้วัด (Metrics & Artifacts):**
  * **Dataset v3 (`split_metadata.json`):** `locked_test_matched = 470 / 470`, `missing = 0`, `locked_copies_deduped = 50`, `test_v3_new = 0`
    * **Stage 1 OBB Growth (v2 → v3):** `artillery_missile` `553 → 1,764` (**+219%**), `heavy_construction` `519 → 1,245` (**+140%**), `military_utility` `908 → 1,684` (**+85%**), `armored_vehicle` `4,998 → 5,629` (**+13%**)
    * **Stage 2 Crops Growth:** `heavy_construction` train `20 → 666` (**33.3×**), val `11 → 81`; `mlrs_sam` `209 → 998`; `sph_artillery` `108 → 269`
  * **Stage 1 OBB (`coarse_6cls_v3`, Best Ep 49 / 50):**
    * **Validation:** `P = 0.6932` | `R = 0.6232` *(+0.0470)* | **`mAP50 = 0.6598`** *(+0.0090)* | **`mAP50-95 = 0.3469`** (`heavy_construction` Val mAP50 พุ่ง `0.269 → 0.462`, Recall `65%`)
    * **Locked Test (470 ภาพ — เทียบ `v2_mil` ตรงๆ):** Overall `mAP50 = 0.608` (vs `0.615`) | **`artillery_missile = 0.325`** *(จาก `0.273`, **+0.052 / +19%**)* | `armored_vehicle = 0.892` *(+0.002)* | `civilian_light = 0.907` | `civilian_heavy = 0.654` *(+0.001)* | `military_utility = 0.688` | `heavy_construction = 0.184` *(จาก `0.257`, domain shift ระหว่าง xView กับ VEDAI/FAIR1M; `0%` false military confusion)*
  * **Stage 2 Species (`species_convnext_tiny_v3.pt`, 25 Ep, 8 Active Classes):**
    * **Overall:** **`Best Val Macro-F1 = 0.8394`** *(จาก `0.7252`, **+0.1142 / +15.7%**)* | **`Balanced Acc = 83.10%`** *(จาก `71.48%`, **+11.62%**)* | **`Val Acc = 94.40%`**
    * **Val Recall (CM):** **`heavy_construction = 94%`** *(ฟื้นจาก `0%` ใน v2, หลุดไป `mbt_tank` แค่ `1%`)*, `sedan = 97%`, `mbt_tank = 92%`, `truck_cargo = 89%`, `military_truck = 83%`, `mlrs_sam = 80%`, `mrap = 76%`, `sph_artillery = 54%`
    * **Held-out Test Recall (CM):** `mbt_tank = 95%` (124), `sedan = 94%` (1,294), `truck_cargo = 87%` (187), `military_truck = 84%` (38), `mlrs_sam = 67%` (6), `mrap = 62%` (8), `sph_artillery = 33%` (9), `heavy_construction = N/A` (0 support ใน v2 test)
  * **Unit Tests:** ผ่าน **39 passed, 1 skipped** (`python -m pytest -q -ra`)
* **ข้อสังเกต / ประเด็นที่พบ (Notes):**
  * Stage 1 `heavy_construction` เก่งขึ้นมากบน `val` (`0.269 → 0.462`) แต่ลดลงบน locked v2 `test` (`0.257 → 0.184`) เพราะ xView (0.3m GSD satellite) มี domain ต่างจาก VEDAI/FAIR1M ใน v2 test
  * Stage 2 คู่สับสนหลักที่เหลือคือ `sph_artillery → mbt_tank` (`28%` บน val / `56%` บน test) เนื่องจากลักษณะป้อมปืน+ตีนตะขาบจากมุมสูงคล้ายกันมาก
  * ไม่จำเป็นต้องรัน Cell 5 บน Colab แล้ว สามารถทดสอบวิดีโอจริงด้วย `vehicle-ui` บน RTX 3050 ของเครื่องตัวเองได้เลย
* **แผนสำหรับขั้นถัดไป (Next Steps):**
  * **Ticket 04:** ✅ เสร็จสิ้นแล้วในช่วงค่ำ (ดูบันทึก Ticket 04 ด้านบน)
  * **Ticket 05:** อัปโหลด Weights v3 + Eval Artifacts ขึ้น Private HF Hub, อัปเดต `README.md` และสรุปรายงาน Phase 3

---

### 📅 2026-12-14 (วันจันทร์) — Phase 3 Ticket 01: ล็อก v2 Test Split (470) + เติม Rare-Class Sources
* **สถานะ:** 🔄 Code/config/tests พร้อม — รอรันจริงบน Colab (GPU + credentials) และยังไม่ push
* **ผู้จัดทำ (Agent):** DeepSeek V4.1 Flash Free (OpenCode; model ID: `deepseek-v4.1-flash-free`)
* **งานที่ทำสำเร็จ (Done):**
  * เพิ่ม `--write-test-lock-manifest` / `--lock-test-manifest` ใน [assemble_obb_dataset.py](../../src/vehicle_detection/data/assemble_obb_dataset.py): pHash JSONL (hex 16), จับคู่ Hamming ≤ 4, closest-match-wins, กัน near-duplicate ของ locked test ออกจาก train/val, เขียน `split_metadata.json` + copy lock ลง archive, fail-fast ถ้า match ได้ 0
  * เพิ่ม [select_yolo_subset.py](../../src/vehicle_detection/data/select_yolo_subset.py) เลือกเฉพาะ tile ที่มีคลาสก่อสร้างจาก xView ก่อนส่ง SAM + กัน output symlink ชี้ไป cache
  * เพิ่ม [pull_datasets.py](../../src/vehicle_detection/data/pull_datasets.py) fallback ดาวน์โหลด Kaggle zip ผ่าน HTTP API เมื่อ `kagglehub` ใช้ไม่ได้ (public dataset ไม่ต้อง auth)
  * รองรับ Kaggle layout ซ้อน (`KIIT-MiTA/`) + metadata `*.yml` ใน [convert_hbb2obb.py](../../src/vehicle_detection/data/convert_hbb2obb.py) / [inspect_datasets.py](../../src/vehicle_detection/data/inspect_datasets.py)
  * เพิ่ม sources `kiit_mita` (artillery/missile/radar/MLRS) + `xview_construction` (excavator/bulldozer/crane/dump truck ฯลฯ) และ taxonomy mappings ใน [datasets.yaml](../../configs/datasets.yaml) / [taxonomy.yaml](../../configs/taxonomy.yaml)
  * อัปเดต [colab_workbench.ipynb](../../notebooks/colab_workbench.ipynb): Cell `2.1` (v2 snapshot + raw pull), Cell `2.1b` ใหม่ (lock 470 + xView subset cap ผ่าน `@param`), Cell `2.4` (assemble ด้วย lock + hard gate + QC + crops), Cell `2.5` (upload `processed_obb_v3.tar`)
* **ผลลัพธ์ / ตัวชี้วัด (Metrics & Artifacts):**
  * **Unit tests:** ผ่าน **38 passed / 1 skipped** (`python -m pytest -q`, 6.64s); test ใหม่ 12 ตัวครอบคลุม lock, CLI, nested Kaggle, subset, fallback, mapping
  * **Real CLI smoke:** lock 2 ภาพจาก synthetic v2 → assemble 6 ภาพ ได้ `train 3 / val 1 / test 2`, `locked matched 2/2`, `missing=0`, `test_v2_locked=2`, `test_v3_new=0`
  * **แหล่งข้อมูลใหม่:** KIIT-MiTA 1,700 ภาพ 7 คลาส (CC BY-NC 4.0), xView 60 คลาส 0.3m GSD (CC BY-NC 4.0) — map เฉพาะคลาสพื้นดิน 12 คลาสเป็น `heavy_construction`
  * **Commit:** `072bff2` (9 ไฟล์, +1177/−58) + `8ca57ea` (notebook gate) — ยังไม่ push; เอกสารส่วนนี้เก็บ local ไม่ commit
* **ปัญหา / ข้อมูลที่ยังขาด (Gaps):**
  * ยังไม่ได้รัน assemble จริงบน Colab จึงยังวัด class counts/crops ไม่ได้
  * ยังไม่ push commits `9fe4b0c`, `458b7fd`, `072bff2` — Colab clone จาก GitHub จะยังไม่เห็นโค้ดใหม่จนกว่าจะ push
  * xView object ก่อสร้างเล็กมากที่ 0.3m GSD; `min_side_px=20` อาจ drop บางกล่อง ต้องดูผล convert จริงก่อนปรับ cap
* **แผนถัดไป:** push (เมื่อผู้ใช้สั่ง) → รัน Cell `1.1` → `2.1` → `2.1b` → `2.2` → `2.3` → `2.4` → `2.5` บน Colab แล้วตรวจ `split_metadata.json`, class counts, crops และ Visual QC
* **รายละเอียดเพิ่มเติม:** [2026-12-14-phase3-ticket01-data-pipeline.md](../reports/2026-12-14-phase3-ticket01-data-pipeline.md)

---

### 📅 2026-12-14 (วันจันทร์) — Local Gradio UI, Stage-2 Batching & Real GPU/UI Verification
* **สถานะ:** ✅ เสร็จสิ้น (ปิดข้อ 1 ก่อนเริ่ม Phase 3 Data)
* **ผู้จัดทำ (Agent):** DeepSeek V4.1 Flash Free (OpenCode; model ID: `deepseek-v4.1-flash-free`)
* **งานที่ทำสำเร็จ (Done):**
  * เพิ่ม Local Gradio UI (`vehicle-ui`, extra `ui`) สำหรับอัปโหลดวิดีโอ รัน 2-stage, แสดงตาราง CSV/JSONL และดาวน์โหลดผลลัพธ์
  * ต่อ Stage-2 crop batching เข้า `VideoPipeline.process_frame` จริง (cap 32), เพิ่ม AMP/FP16 เฉพาะ CUDA, reset tracker/voting state และคืน VRAM เมื่อเปลี่ยน weights หรือกด Clear
  * แปลงผล `mp4v` → H.264 (`libx264`, `yuv420p`, `faststart`), เพิ่ม guard/ข้อความ error ภาษาไทย และ normalize ค่า `gr.Video`
  * อัปเดต README/config/pyproject และเพิ่ม tests (UI helpers, empty weights, HF path preservation, Stage-2 batch)
* **ผลลัพธ์ / ตัวชี้วัด (Metrics & Artifacts):**
  * **Unit tests:** ผ่าน **27 / 27** (`python -m pytest -q`)
  * **Real 2-Stage (RTX 3050 6GB):** 30 เฟรม, 11.9s, H.264, VRAM สูงสุด 238.7 MB, ไม่มี warning `half`
  * **UI E2E (Gradio 6.33):** คลิป 24 เฟรม → 3 tracks, H.264; รัน 2 งานโดย Clear VRAM ระหว่างรอบ (2188 → 1966 MiB); error path ไม่มีวิดีโอขึ้นข้อความไทย; console errors 0
  * **Commit:** `9fe4b0c` (11 ไฟล์, +1120/−44) — ยังไม่ push
* **ปัญหา / ข้อมูลที่ยังขาด (Gaps):**
  * ยังไม่มี image upload ตามถ้อยคำ stretch goal (“วิดีโอ/ภาพทดสอบ”)
  * โฟลเดอร์ `runs/gradio_ui/run_*` สะสม; ยังไม่มี retention/cleanup
  * ทดสอบเฉพาะ Gradio 6.33 และยังไม่ได้ทดสอบดาวน์โหลด weights จริงจาก private HF repo
* **แผนถัดไป:** เริ่ม Phase 3 Data (เติม `artillery_missile` / `heavy_construction`) ตามแผนเดิม
* **รายละเอียดเพิ่มเติม:** [2026-12-14-gradio-ui-change-report.md](../reports/2026-12-14-gradio-ui-change-report.md)

---

### 📅 2026-12-10 (วันพฤหัสบดี) — Phase 2 Completion: Stage 1 OBB (Ep 50), Stage 2 `ConvNeXt-Tiny`, Real 2-Stage Tracking & Private HF Release
* **สถานะ:** ✅ เสร็จสิ้น (ปิด Core Phase 2 ครบทุกขั้นตอนก่อนแผน)
* **งานที่ทำสำเร็จ (Done):**
  * **Stage 1 OBB (`coarse_6cls_v2_mil`):** Resume เทรน `yolo11m-obb.pt` (`imgsz=1024`, `batch=16`) บน Colab **NVIDIA L4** จาก Epoch 28 จนครบ **Epoch 50 / 50** เก็บช่วง `close_mosaic=10` (Ep 41–50) ครบสมบูรณ์
  * **Stage 1 Evaluation (`Cell 3.2`):** รันประเมินผล `coarse_6cls_v2_mil/weights/best.pt` ครบทั้ง `val` และ `test` split พร้อมบันทึก `confusion_matrix_normalized.png`, PR/F1 curves และตารางเทียบ `coarse_6cls_v1` vs `coarse_6cls_v2_mil`
  * **Stage 2 Species Classifier (`Cell 4.1`):** Auto-extract upright crops (`128×128`) และเทรน **`ConvNeXt-Tiny`** (25 Epochs) ด้วย `WeightedRandomSampler` (`1/√count`), `MIN_TRAIN_SAMPLES=15` และ Macro-F1 checkpointing เซฟลง Drive (`species_convnext_tiny.pt`)
  * **End-to-End Video Tracking (Real 2-Stage — `Cells 5.1`–`5.2`):** ทดสอบ pipeline จริงครบ 2 ด่าน (`coarse_6cls_v2_mil/weights/best.pt` + `timm` `species_convnext_tiny.pt`) บนคลิป Mixkit Full HD (`339` เฟรม)
  * **Hugging Face Model Release:** อัปโหลด `best.pt`, `species_convnext_tiny.pt`, `results.csv`, `results.png` และ `eval_{val,test}_confusion_matrix_normalized.png` ขึ้น Private Model Repo (`Pokzy/vehicle-detection-phase2-weights`) และอัปเดตรายงาน [2026-12-08-vehicle-detection-baseline-report.md](../reports/2026-12-08-vehicle-detection-baseline-report.md)
* **ผลลัพธ์ / ตัวชี้วัด (Metrics & Artifacts):**
  * **Stage 1 OBB (`coarse_6cls_v2_mil`, 50 Epochs บน L4):**
    * **Validation (Best Ep 49):** `Precision = 0.7532` | `Recall = 0.5762` | **`mAP50 = 0.6508`** *(พุ่งจาก `0.5292` ที่ Ep 26 → +0.1216)* | **`mAP50-95 = 0.3463`** *(พุ่งจาก `0.2659` ที่ Ep 27 → +0.0804)*
    * **Test Split (`EVAL_SPLIT='test'`):** Overall `P = 0.7286` | `R = 0.5627` | **`mAP50 = 0.6146`** | **`mAP50-95 = 0.3489`**
    * **Test Per-Class `mAP50`:** `civilian_light = 0.9151`, `armored_vehicle = 0.8901`, `military_utility = 0.6990`, `civilian_heavy = 0.6534`, `artillery_missile = 0.2730`, `heavy_construction = 0.2567`
  * **Stage 2 Species Classifier (`ConvNeXt-Tiny`, 25 Epochs, 8 Active Classes):**
    * **Overall:** **`Best Macro-F1 = 0.7252`** | **`Val Acc = 96.48%`** | **`Balanced Acc = 71.48%`** (ตัด `ltv_humvee`, `suv_van` ออกถูกต้อง)
    * **Per-Class Validation F1:** `sedan = 0.987` (4,099), `mbt_tank = 0.950` (363, Rec `97.2%`), `truck_cargo = 0.870` (379), `military_truck = 0.811` (132), `mlrs_sam = 0.773` (41), `sph_artillery = 0.710` (17), `mrap = 0.701` (44), `heavy_construction = 0.000` (11) *(7 คลาสหลักที่ไม่รวม `heavy_construction` เฉลี่ย ~0.829 F1)*
  * **Real 2-Stage Video Tracking (Mixkit Full HD):** `35` unique tracks | `frame_count < 3 = 0` (`min=4`, `max=91`) | `coarse_name = {'civilian_light': 35}` | `fine_species = {'sedan': 33}` + `2` unlocked tracks สั้น (~5 เฟรม) | **0 False Positives เป็นรถทหารบนถนนไฮเวย์**
  * **Private HF Model Repo:** `https://huggingface.co/Pokzy/vehicle-detection-phase2-weights` (`best.pt` 42.32 MB, `species_convnext_tiny.pt` 111.38 MB, `results.csv`, `results.png`, `eval_{val,test}_confusion_matrix_normalized.png`)
* **ปัญหา / อุปสรรค (Blockers & Notes):**
  * Stage 2 คลาส `heavy_construction` มี val support เพียง 11 ภาพ (train 20 ภาพ) ทำให้ F1 เป็น `0.000` และ Stage 1 คลาส `artillery_missile` / `heavy_construction` มีจำนวนตัวอย่างน้อยกว่าคลาสอื่นมาก (~500 boxes เทียบกับ `civilian_light` 103k) จึงเป็นเป้าหมายหลักในการเติมข้อมูลใน Phase 3
  * `colab-mcp` `get_cells(includeOutputs=true)` บน Cell ที่แสดงรูปหรือ log ยาวจะเกิด timeout 3 นาที — แก้ด้วยการรัน Cell สรุปผลแบบ CPU-only สั้นๆ แทน
* **แผนสำหรับระยะถัดไป (Phase 3 / Next Steps):**
  * เติมข้อมูลมุมสูงสำหรับ `artillery_missile` และ `heavy_construction` (ทั้ง Stage 1 OBB และ Stage 2 Crops) เพื่อดัน Recall/F1 ของ 2 คลาสที่ข้อมูลน้อยที่สุด
  * ทดสอบ Real 2-Stage Video Tracking บนฟุตเทจโดรนที่มีรถทหาร/รถก่อสร้างจริง และปรับจูน Tracking/Voting hyperparameters
  * *(Stretch)* Export ONNX FP16 + Benchmark FPS/VRAM และเพิ่มโหมด Inference-Only ใน `README.md` ที่โหลด weights ตรงจาก Private HF Hub

---

### 📅 2026-12-09 (วันพุธ) — Multi-Source OBB Assembly, SAM2.1 `hbb2obb`, Private HF Archive & P2 Mixkit Re-Verify
* **สถานะ:** ✅ เสร็จสิ้น
* **งานที่ทำสำเร็จ (Done):**
  * แก้ไข [colab_workbench.ipynb](../../notebooks/colab_workbench.ipynb) ให้รองรับ `nbformat 4.5` metadata ครบถ้วน, รัน `pull_all_datasets` ใน kernel ให้เข้าถึง Colab Secrets, ปรับ Cell `2.3` ให้บันทึก chunk checkpoint ลง Google Drive (`--checkpoint-dir`), และปรับ Cell `5.1` ให้สลับใช้ `coarse_6cls_v1/weights/best.pt` + คลิป `.mp4` ใน `{RUNS_ROOT}/videos/` อัตโนมัติ
  * เพิ่ม FAIR1M XML OBB Parser (`parse_fair1m_xml` ตัดจุดปิดซ้ำจุดที่ 5 ใน `<points>`) และ `polygon_norm_to_obb_norm` (`cv2.minAreaRect()`) สำหรับแปลง 14 `yolo_polygon` lines ใน `mil_det` โดยตรงโดยไม่ผ่าน SAM
  * อัปเดต [taxonomy.yaml](../../configs/taxonomy.yaml) map คลาสที่ตกหล่น (`Civilian car`, `Engineeer-vehicle`, `Technical`, `Signal-EWar`, `AAA` ใน `mv_detection_fecl` และ `heavy vehicle` → `armored_vehicle` แบบ `fine: null` ใน `mil_det` หลังตรวจกริดตัวอย่าง `heavy_vehicle_grid.jpg`) และปิด `mvrsd_dataset` (`enabled: false`) ใน [datasets.yaml](../../configs/datasets.yaml)
  * แก้ไข flag CLI ของ `rfonod/hbb2obb` ใน [convert_hbb2obb.py](../../src/vehicle_detection/data/convert_hbb2obb.py) ให้ใช้ positional `img_source` + `--hbb_dir` / `--obb_dir` / `--sam_models` / `--normalize` / `--models_dir` และรัน SAM (`sam2.1_b` บน Colab `Tesla T4`) แปลงข้อมูล HBB จนจบทั้ง 2 แหล่งพร้อม Drive checkpointing
  * รัน Cell `2.4` Assemble + pHash Dedup + Visual QC (`visual_qc_grid.jpg` คัดลอกเก็บใน Drive และ**ผ่านการตรวจสอบด้วยตาโดยผู้ใช้แล้ว ✅**) + สกัด Stage 2 Crops และ Cell `2.5` แพ็ก `processed_obb.tar` อัปโหลดขึ้น Private Hugging Face Dataset (`Pokzy/vehicle-detection-obb-processed`) พร้อมทดสอบ `download_archive_from_hf` round-trip สำเร็จ
  * รัน Cell `5.1` + `5.2` เพื่อ re-verify P2 tracking fixes บนคลิป Mixkit Full HD (`339` เฟรม) ด้วย weights `coarse_6cls_v1/weights/best.pt`
  * **รอบเย็น/ค่ำ — เริ่มเทรน Phase 2 OBB (`coarse_6cls_v2_mil`):** เทรน `yolo11m-obb.pt` (`imgsz=1024`, `batch=16`, `epochs=50`, `close_mosaic=10`) บน Colab **GPU L4** ถึง **Epoch 27 / 50** (เก็บ `last.pt` และ `best.pt` ลง Drive เรียบร้อย) และอัปเกรด [colab_workbench.ipynb](../../notebooks/colab_workbench.ipynb) เพิ่ม Cell `3.1` (`RESUME=True` แบบสะอาด + VRAM guard), Cell `3.2` (Per-Class Evaluation + Confusion Matrix + เทียบ `v1` vs `v2`) และ Cell `4.1` (Imbalance-aware `WeightedRandomSampler` + Macro-F1 Checkpointing)
* **ผลลัพธ์ / ตัวชี้วัด (Metrics & Artifacts):**
  * **Colab Pre-Merge Audit (`Cell 2.2`):** `vedai_512` (1,246 imgs), `fair1m` (1,733 imgs / 1,732 XMLs), `aerial_vehicle_obb` (29,125 imgs), `mv_detection_fecl` (3,031 imgs, `needs_hbb2obb=YES`), `mil_det` (9,800 imgs, `needs_hbb2obb=YES`)
  * **SAM2.1 (`sam2.1_b`) `hbb2obb` (`Cell 2.3`):**
    * `mv_detection_fecl`: `3,031` ไฟล์, kept `3,610` OBB boxes (`dropped_small(<20px)=5,687`, `dropped_exact_hbb_fallback=7`, `masked=1,603` imgs)
    * `mil_det`: `9,800` ไฟล์, kept `5,757` OBB boxes (`poly_converted=14`, `dropped_small(<20px)=4,181`, `dropped_exact_hbb_fallback=177`, `masked=2,038` imgs)
  * **Assembled 6-Class OBB Dataset (`Cell 2.4`):** `7,511 train` / `1,408 val` / `470 test` (`9,389` ภาพหลัง dedup), `125,103` objects ใน `fine_labels_manifest.jsonl` (`civilian_light: 103,051`, `civilian_heavy: 15,074`, `armored_vehicle: 4,998`, `military_utility: 908`, `artillery_missile: 553`, `heavy_construction: 519`)
  * **Stage 2 Upright Crops (`/content/classifier_crops`):** `26,024 train` / `5,088 val` across `10` fine species (`sedan: 20,221/4,099`, `truck_cargo: 2,498/379`, `mbt_tank: 2,068/363`, `military_truck: 665/132`, `mrap: 223/44`, `mlrs_sam: 209/41`, `sph_artillery: 108/17`, `heavy_construction: 20/11`, `suv_van: 7/1`, `ltv_humvee: 5/1`)
  * **Visual QC (`Cell 2.4`):** `visual_qc_grid.jpg` (`1.22 MB`) ผ่านการตรวจด้วยตาโดยผู้ใช้แล้ว (OBB boxes, 6-class taxonomy labels และ masked regions เรียบร้อย)
  * **Private HF Dataset (`Cell 2.5`):** `processed_obb.tar` (`5,509.3 MB`) บน `https://huggingface.co/datasets/Pokzy/vehicle-detection-obb-processed` (round-trip restore ผ่าน `download_archive_from_hf` ครบ `dataset.yaml` + `7,511` train imgs)
  * **Phase 2 OBB Training (`coarse_6cls_v2_mil` — 27/50 Epochs บน L4):** ใช้เวลา `2.68 ชม.` (~`6 นาที/epoch`), Best `mAP50 = 0.5292` (Ep 26), Best `mAP50-95 = 0.2659` (Ep 27), Precision `0.5984`, Recall `0.5098`, Val Loss ยังลดลงต่อเนื่องและยังไม่เข้าช่วง `close_mosaic=10` (Ep 41–50)
  * **Mixkit P2 Re-Verify (`Cells 5.1`–`5.2`):** `339` เฟรม @ `7.7 Avg FPS`, `39` unique tracks, **`MIN_FRAME_COUNT=3` (`0` tracks ที่สั้นกว่า 3 เฟรม)**, **`100%` consistency** ระหว่าง `coarse_name` กับ `fine_species` (`civilian_heavy`↔`truck_cargo`: 17 + unlocked 3; `civilian_light`↔`sedan`: 14 + unlocked 5)
  * **Unit Tests:** ผ่านครบ **20 / 20 tests** บน Python 3.10
* **ปัญหา / อุปสรรค (Blockers & Notes):**
  * `colab-mcp` `get_cells(includeOutputs=true)` บน Cell `2.4` เกิด timeout 3 นาทีจากการ serialize รูป `visual_qc_grid.jpg` (1.22 MB) แต่ตัวงานบน Colab VM ทำงานเสร็จสมบูรณ์; ตรวจเช็กผลผ่านสคริปต์ตรวจสอบโดยตรงแทน
  * CLI flags ของ `rfonod/hbb2obb` เวอร์ชันจริงต่างจากสมมติฐานเดิม จึงปรับแก้ใน [convert_hbb2obb.py](../../src/vehicle_detection/data/convert_hbb2obb.py) และทดสอบ 1-image + 20 unit tests ก่อนรันจริง
  * เทรน `coarse_6cls_v2_mil` รอบแรกหยุดที่ **Epoch 27/50** (ครึ่งทาง) — เหลืออีก 23 Epochs (~2.3 ชม. บน L4) และต้อง Resume บน **L4** เพื่อให้รองรับ `batch=16` ของ `yolo11m-obb @ 1024`
* **แผนสำหรับวันถัดไป / บันทึกส่งต่อ (Next Steps — ดู Tickets ย่อยใน [2026-12-10/00-handoff.md](../handoff/2026-12-10/00-handoff.md)):**
  * **Ticket 01 (`Resume Stage 1 OBB`):** รัน Cell `1.1` → `2.1` (`FAST_PULL_FROM_HF=True`) → `3.1` (`RESUME=True`) บน **L4** เพื่อเทรน `coarse_6cls_v2_mil` ต่อจาก Epoch 28 → 50 (~2.3 ชม.)
  * **Ticket 02 (`Stage 1 Evaluation`):** รัน Cell `3.2` ประเมิน `best.pt` บน `val` & `test` ดู mAP50 รายคลาส + Confusion Matrix (`armored_vehicle`/`artillery_missile` vs `heavy_construction`) และเทียบ `v1` vs `v2`
  * **Ticket 03 (`Stage 2 Species Classifier`):** รัน Cell `4.1` เทรน `ConvNeXt-Tiny` (25 Epochs, ~10–15 นาที บน L4) พร้อม Auto-Extract Crops + Imbalance-Aware Sampler + Macro-F1 Checkpointing → `species_convnext_tiny.pt`
  * **Ticket 04 (`End-to-End Video Tracking`):** รัน Cell `5.1`–`5.2` ทดสอบจริงด้วยโมเดลจริงทั้ง 2 ด่าน (`coarse_6cls_v2_mil/weights/best.pt` + `species_convnext_tiny.pt` แทน `mock`) และตรวจ `*_tracks_summary.csv`
  * **Ticket 05 (`Release & Report Prep`):** อัปโหลด `best.pt` + `species_convnext_tiny.pt` ขึ้น Private Hugging Face Hub และบันทึกสรุปผลลง Daily Log / Phase 2 Report
  * **สถานะ Tickets (`2026-12-09`):** ปิดครบ `01`–`05` (`done`) ใน [2026-12-09/00-handoff.md](../handoff/2026-12-09/00-handoff.md) | เปิดคิวใหม่ `01`–`05` ใน [2026-12-10/00-handoff.md](../handoff/2026-12-10/00-handoff.md)

---

### 📅 2026-12-08 (วันอังคาร) — Phase 1 Civilian Baseline (VEDAI), Cross-Domain Tracking, P2 Hardening & Docs/Git Setup
* **สถานะ:** ✅ เสร็จสิ้น
* **งานที่ทำสำเร็จ (Done):**
  * ออกแบบและสร้าง Modular Python Package `src/vehicle_detection/` ครบทุกส่วน (2-Level Taxonomy `6 Coarse ↔ 16 Fine`, YOLO11-OBB Detector, BoT-SORT `sparseOptFlow` CMC, WarpAffine Upright Cropper, `TimmSpeciesClassifier` + `TemporalVotingAggregator`, `VideoPipeline`, CLI `vehicle-track`, Dataset Mappers สำหรับ VEDAI/DOTA/Roboflow OBB)
  * รวม Colab Notebook เป็นไฟล์เดียว [colab_workbench.ipynb](../../notebooks/colab_workbench.ipynb) แบบ Ephemeral `/content/data` (Zero Drive Bloat) และเชื่อมต่อ `colab-mcp` ตรวจสอบข้อมูลจริงก่อนเทรน
  * เทรน **Phase 1 Civilian Baseline** (`yolo11s-obb`, `imgsz=1024`, 30 Epochs) บน Google Colab `Tesla T4` และทดสอบ Cross-Domain Video Tracking บนคลิปทางด่วน Full HD (`mixkit-highway-...-full-hd.mp4`)
  * ดำเนินการ **P2 Hardening** แก้ไขปัญหาที่พบจากผล Tracking จริง:
    * ซิงก์ `coarse_name` กับ `fine_species` ที่ล็อกแล้วใน [species_classifier.py](../../src/vehicle_detection/classifier/species_classifier.py) และใช้ Majority Vote ใน [video_pipeline.py](../../src/vehicle_detection/pipeline/video_pipeline.py)
    * เพิ่ม `output.min_track_frames: 3`, ปรับ `detector.conf: 0.35`, `min_crop_px: 20`, `min_sharpness: 15.0` ใน [pipeline.yaml](../../configs/pipeline.yaml)
  * จัดทำรายงาน Phase 1 Baseline ([2026-12-08-vehicle-detection-baseline-report.md](../reports/2026-12-08-vehicle-detection-baseline-report.md)), แผน Daily Progress นี้, เพิ่ม Dataset Copyrights/Citations ใน `README.md`, และ Push ขึ้น GitHub (`Pokkhrong-R/Vehicle_Detection`)
  * **รอบบ่าย — สร้างระบบ Colab-First Multi-Source OBB Data Pipeline:**
    * ปรับ Stage 1 Taxonomy ใน [taxonomy.yaml](../../configs/taxonomy.yaml) เป็น **6 คลาสหลักสมดุล** (`0: civilian_light`, `1: civilian_heavy`, `2: military_utility`, `3: armored_vehicle`, `4: artillery_missile`, `5: heavy_construction`) — ยุบ `armored_wheeled` + `armored_tracked` ลด Label Noise จาก `AFV`/`APC/IFV`, แยก `heavy_construction` (`Excavator`/`MCV`) เป็น Hard-Negative ชัดเจน และคง `Truck Tractor` ไว้ใน `civilian_heavy`
    * สร้าง [datasets.yaml](../../configs/datasets.yaml) ตั้งค่าแหล่งข้อมูล 6 ชุด (Group A: VEDAI 512, FAIR1M, Kaggle Aerial OBB | Group B: Roboflow `mv_detection-fecl`, `mil-det`, `mvrsd_dataset`) พร้อม `max_images` cap แบบสุ่มล็อก seed และ Private HF Dataset sync
    * เขียนโมดูล Data Pipeline ครบชุด: [pull_datasets.py](../../src/vehicle_detection/data/pull_datasets.py), [inspect_datasets.py](../../src/vehicle_detection/data/inspect_datasets.py), [convert_hbb2obb.py](../../src/vehicle_detection/data/convert_hbb2obb.py) (รองรับ `rfonod/hbb2obb`, เก็บรถมุม `0°/90°` จริง, ปฏิเสธเฉพาะ exact HBB fallback และมี Missing-Label Guard `mask_objects`/`drop_image`/`warn`), [assemble_obb_dataset.py](../../src/vehicle_detection/data/assemble_obb_dataset.py) (pHash Dedup + Seeded Cap + `fine_labels_manifest.jsonl`), [visual_qc.py](../../src/vehicle_detection/data/visual_qc.py) และอัปเดต [extract_rotated_crops.py](../../src/vehicle_detection/data/extract_rotated_crops.py) โหมด `--manifest`
    * อัปเดต [colab_workbench.ipynb](../../notebooks/colab_workbench.ipynb) ให้ `git clone/pull` จาก GitHub ตรงลง `/content/` และรัน Cell `2.1`–`2.5` ครบวงจร
* **ผลลัพธ์ / ตัวชี้วัด (Metrics & Artifacts):**
  * **VEDAI Audit:** `1,246` ภาพ RGB (`1,060` train / `186` val), `3,531` OBBs (`civilian_light`: 3,034, `civilian_heavy`: 497), `unmatched_imgs=0`, `bad_cols={}`
  * **YOLO11s-OBB (30 Epochs / ~29.4 นาที บน T4):** **Best mAP50 = `0.853`** (Ep 25), **Best mAP50-95 = `0.425`** (Ep 24), Final Precision = `0.862`, Recall = `0.791` | Confusion Matrix: `civilian_light` **94%**, `civilian_heavy` **80%**
  * **Video Tracking (Mixkit 339 เฟรม):** จับและติดตามรถต่อเนื่องยาว **50–108 เฟรม** (`max_det_conf` 0.70–0.81)
  * **Unit Tests:** ผ่านครบ **18 / 18 tests** (เพิ่ม [test_data_pipeline.py](../../tests/test_data_pipeline.py) 6 เคสใหม่ ครอบคลุม Format Inspection, SAM Post-Filter + Missing-Label Mask/Drop, Genuine `0°` Preservation, pHash Dedup, Seeded `max_images` Cap, Visual QC และ Stage 2 Manifest Handoff)
  * **Artifacts:** `best.pt` (18.93 MB), `results.png`, `confusion_matrix_normalized.png`, `val_batch0_pred.jpg`, `tracked_frame_sample.jpg`, `*_tracked.mp4` (51.63 MB), `*_tracks_summary.csv`
* **ปัญหา / อุปสรรค (Blockers & Notes):**
  * ชุดข้อมูล Roboflow (`military-xmb2h/military-drone-detection`) และ Kaggle (`militaryaircraftdetectiondataset`) ในรอบแรกเป็นเครื่องบิน/โดรน จึงเปลี่ยนมาใช้แผน Multi-Source Assembly (6 แหล่ง) + SAM `hbb2obb` พร้อม Inspection Step ก่อนรวมข้อมูล
  * `colab-mcp` `run_code_cell` มี timeout ~30 วินาที จึงควรรัน Video Tracking คลิปยาวและ SAM `hbb2obb` บนหน้า Colab โดยตรง
* **แผนสำหรับวันพรุ่งนี้ (Next Steps — พุธ 09 ธ.ค.):**
  * ใส่ `ROBOFLOW_API_KEY` และ `HF_TOKEN` ใน Colab Secrets แล้วรัน Cell `1.1` → `2.1` → `2.2` เพื่อตรวจจำนวนภาพ/คลาสจริงของทั้ง 6 แหล่งข้อมูล
  * รัน Cell `2.3` (`hbb2obb`) → `2.4` (Assemble + ตรวจ Visual QC Grid 24 ภาพ) → `2.5` (อัปโหลด `processed_obb.tar` ขึ้น Private HF Dataset)

---

## 4. เทมเพลตบันทึก Log รายวัน (คัดลอกไปต่อด้านบนทุกวัน)

```markdown
### 📅 YYYY-MM-DD (วัน...) — [หัวข้องานหลัก]
* **สถานะ:** ✅ เสร็จสิ้น / 🔄 กำลังดำเนินการ / ⏸️ เลื่อน (มีงานแทรก)
* **งานที่ทำสำเร็จ (Done):**
  * ...
* **ผลลัพธ์ / ตัวชี้วัด (Metrics & Artifacts):**
  * ...
* **ปัญหา / อุปสรรค / งานแทรก (Blockers & Interruptions):**
  * ...
* **แผนสำหรับวันพรุ่งนี้ (Next Steps):**
  * ...
```
