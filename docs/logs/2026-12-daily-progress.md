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
| **🎯 Core (Must-Have)** | 1. พัฒนา Package สถาปัตยกรรม 2-Level OBB + BoT-SORT CMC + Colab Workbench + เทรน **Phase 1 Civilian Baseline (VEDAI)** (`✅`)<br>2. ปรับจูน Tracking/Voting (`P2 Hardening`), ตั้งค่า **GitHub Repo**, จัดทำเอกสาร Baseline Report และสร้าง **Colab-First Multi-Source OBB Data Pipeline** (ปรับ Taxonomy 6 คลาสสมดุล + SAM `hbb2obb` + pHash Dedup + Visual QC + Private HF Archive) (`✅`)<br>3. รัน Pull + Inspect + SAM `hbb2obb` + Assemble ชุดข้อมูล 6 แหล่งบน Colab GPU และตรวจสอบ Visual QC Grid ก่อนเทรน<br>4. เทรน **Phase 2 YOLO11-OBB (ครบ 6 คลาสสมดุล)** บน Colab T4/L4 (60–100 Epochs + Early Stopping)<br>5. สกัด Upright Rotated Crops (128×128) จาก `fine_labels_manifest.jsonl` + เทรน **Fine-Grained Species Classifier** (`ConvNeXt-Tiny`) แทน `mock`<br>6. ทดสอบ End-to-End Video Tracking ด้วยโมเดลจริงทั้ง 2 ด่าน, อัปโหลด Weights ขึ้น **Hugging Face Hub** และสรุปรายงาน Phase 2 |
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
| **09 ธ.ค.** | พ. | Core | รัน Colab Cell `1.1` → `2.1` (Pull 6 แหล่ง) → `2.2` (Inspection Report) → `2.3` (SAM `hbb2obb`) → `2.4` (Assemble + Visual QC Grid) → `2.5` (Upload `processed_obb.tar` ขึ้น Private HF Dataset) + Re-verify P2 บนคลิป Mixkit | `inspection_report.json`, `visual_qc_grid.jpg`, `processed_obb.tar` บน Private HF Dataset | 📋 |
| **10 ธ.ค.** | พฤ. | 🏖️ วันหยุด | *(วันรัฐธรรมนูญ — ยืดหยุ่น)* พักผ่อน หรือคัดเลือก/ตรวจสอบ `data.yaml` ของ Dataset รถทหารเพิ่มเติม | — | 📋 |
| **11 ธ.ค.** | ศ. | 🛡️ Buffer | เคลียร์งานค้าง + ทดสอบดึงและ Map Dataset รถทหารใน Cell 2.2 + 2.4 พร้อมเช็ก `[AUDIT]` ครบ 6 คลาส (`unmatched_imgs=0`, `bad_cols={}`) | Dataset 6 คลาสพร้อมเทรนบน `/content/data` + Mapping Profile ผ่าน Audit | 📋 |

---

### 🔹 Week 3 (14 – 18 ธ.ค.): Phase 2 Full 6-Class OBB Training & Species Classifier
| วันที่ | วัน | ประเภท | แผนงานประจำวัน | ผลลัพธ์ที่คาดหวัง (Deliverables) | สถานะ |
| :--- | :---: | :---: | :--- | :--- | :---: |
| **14 ธ.ค.** | จ. | Core | ตรวจ Class Balance 6 คลาส & Augmentation + เทรน **Phase 2 YOLO11-OBB** (`yolo11s-obb` / `yolo11m-obb`, 60–100 Epochs, `patience=20`) | `best.pt` (6 คลาสครบ) + Training Curves (`results.png`) | 📋 |
| **15 ธ.ค.** | อ. | Core | ประเมินผล Phase 2 OBB (mAP50 รายคลาส, Confusion Matrix รถทหาร vs `heavy_construction`) + Error Analysis | กราฟ Confusion Matrix 6 คลาส + บันทึกจุดที่ต้องปรับปรุง | 📋 |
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
