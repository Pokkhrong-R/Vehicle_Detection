# รายงานผลการทดลองและสถาปัตยกรรมระบบต้นแบบ: การตรวจจับ ติดตาม และจำแนกยานพาหนะมุมมองโดรน (VehicleDetection Phase 1 Baseline)

**วันที่จัดทำ:** 8 ธันวาคม 2026  
**ชุดข้อมูลต้นแบบ:** `VEDAI 512` (1,246 ภาพ RGB มุมมองทางอากาศ, 3,531 OBB instances — Civilian Baseline)  
**สภาพแวดล้อมการเทรน:** Google Colab (`Tesla T4 16GB`, Ephemeral SSD `/content/data`, Ultralytics `YOLO11s-OBB`)  
**โฟลเดอร์ผลลัพธ์อ้างอิง:** `VehicleDetection_Runs/obb/coarse_6cls_v1` และ `VehicleDetection_Runs/track_out`

---

## 1. บทสรุปผู้บริหาร (Executive Summary)

เอกสารฉบับนี้สรุปสถาปัตยกรรม ขั้นตอนการพัฒนา และผลการทดลองจริงของระบบต้นแบบ **Drone-View Civilian & Military Vehicle Detection & Tracking** แบบ **2-Level Coarse-to-Fine OBB Pipeline** (`YOLO11-OBB` + `BoT-SORT CMC` + `Upright Rotated Cropper` + `Temporal EMA Voting`) ซึ่งออกแบบให้รองรับวิดีโอ RGB จากโดรนโดยไม่ต้องพึ่งพากล้อง Thermal หรือ Telemetry

> [!IMPORTANT]
> **ผลลัพธ์หลักจาก Phase 1 Baseline บน Tesla T4 (30 Epochs / ~29.4 นาที):**
> * โมเดล **`yolo11s-obb`** (`imgsz=1024`, `batch=8`, AMP FP16) ทำคะแนนสูงสุด **mAP50 = 0.853** (Epoch 25), **mAP50-95 = 0.425** (Epoch 24) และที่ Epoch 30 ได้ **Precision = 0.862**, **Recall = 0.791** โดยกราฟ Loss ยังลดลงต่อเนื่องไม่มีอาการ Overfit
> * **Confusion Matrix (Normalized):** แยก `civilian_light` ถูก **94%** และ `civilian_heavy` ถูก **80%** (อีก 4 คลาสทหารเป็น 0 ตามคาด เนื่องจากรอบนี้ใช้ VEDAI เป็น Civilian Baseline)
> * **Cross-Domain Video Tracking:** นำ `best.pt` ไปรันบนคลิปทางด่วนมุมสูง Full HD (`mixkit-highway-...-full-hd.mp4`, 339 เฟรม) สามารถจับและติดตามรถต่อเนื่องยาว **50–108 เฟรม** ได้หลายคัน (`max_det_conf` 0.70–0.81)
> * **Pipeline Hardening (P2):** ตรวจพบจุดบกพร่องจากผล Tracking จริง (26 one-frame noise tracks และ `coarse_name` สลับไม่ตรงกับ `fine_species` ที่ล็อกแล้ว) และดำเนินการแก้ไขพร้อมเพิ่ม Unit Tests จนผ่านครบ **12 / 12 tests**

---

## 2. แผนผังการทำงานของระบบ (System & Tracking Flowcharts)

### 2.1 ภาพรวม End-to-End Colab Ephemeral Pipeline

```mermaid
flowchart TD
    A["Ephemeral Colab SSD (/content/data)"] --> B["Cell 2.1: Pull VEDAI RGB OBB (1,246 imgs)"]
    A --> C["Cell 2.2: Pull Military OBB (Roboflow yolov8-obb)"]
    A --> D["Cell 2.3: Pull Military ImageFolder (Kaggle)"]
    B --> E["Cell 2.4: map_datasets.py -> Unified 6-Class YOLO-OBB + Data Audit"]
    C --> E
    E --> F["Split 85/15 (Train: 1,060 / Val: 186) + Symlink Images"]
    F --> G["Cell 3.1: Train YOLO11s-OBB (imgsz=1024, degrees=180, copy_paste=0.3)"]
    G --> H["Google Drive: best.pt (18.9 MB)"]
    F --> I["extract_rotated_crops.py -> Upright 128x128 Crops"]
    D --> I
    I --> J["Cell 4.1: Train ConvNeXt-Tiny Species Classifier (Phase 2)"]
    H --> K["Cell 5.1: VideoPipeline (OBB + BoT-SORT CMC + Temporal Voting)"]
    J -. "Optional / Mock in Phase 1" .-> K
    K --> L["Google Drive Outputs: *_tracked.mp4, *_frame_detections.jsonl, *_tracks_summary.csv"]
```

### 2.2 กลไกการทำงานรายเฟรมของ `VideoPipeline` (หลังปรับปรุง P2)

```mermaid
flowchart TD
    V["Input Drone Video Frame (RGB)"] --> DT["Stage 1: YOLO11-OBB + BoT-SORT (sparseOptFlow CMC, conf=0.35)"]
    DT --> ID["Extract OBB (cx, cy, w, h, angle) & track_id"]
    ID --> SCHED{"ถึงรอบจำแนก (ทุก 5 เฟรมต่อ Track ID)?"}
    SCHED -- "ยังไม่ถึงรอบ" --> DEC["get_decision(track_id, coarse_name)"]
    SCHED -- "ถึงรอบ" --> CROP["WarpAffine Upright Crop (128x128, pad=15%)"]
    CROP --> GATE{"Quality Gate (short_side >= 20px, Laplacian >= 15.0)"}
    GATE -- "ไม่ผ่านเกณฑ์" --> DEC
    GATE -- "ผ่านเกณฑ์" --> CLS["Stage 2: Species Classifier (timm / mock)"]
    CLS --> EMA["Temporal EMA Voting (alpha=0.35, min_votes=2, restrict_to_coarse=True)"]
    EMA --> LOCK{"is_locked (votes>=2 & conf>=0.55)?"}
    LOCK -- "Locked" --> SYNC["Sync coarse_name จาก parent coarse ของ fine_species"]
    LOCK -- "Identifying" --> MAJ["ใช้ Majority Vote ของ coarse_counts"]
    DEC --> RENDER["Render OBB + Heading Arrow + Trail + Track ID"]
    SYNC --> RENDER
    MAJ --> RENDER
    RENDER --> OUT["Filter min_track_frames >= 3 -> *_tracks_summary.csv"]
```

---

## 3. สถาปัตยกรรมและวิธีการทดลอง (Methodology)

### 3.1 โครงสร้าง 2-Level Taxonomy (`configs/taxonomy.yaml`)
* **ระดับ Coarse (6 คลาสสำหรับ YOLO11-OBB):** `civilian_light`, `civilian_heavy`, `military_utility`, `armored_wheeled`, `armored_tracked`, `artillery_missile`
* **ระดับ Fine-Grained (16 สายพันธุ์สำหรับ Classifier):** ครอบคลุมตั้งแต่รถพลเรือน (`sedan`, `suv_van`, `pickup`, `truck_cargo`, `bus`, `heavy_construction`) ไปจนถึงรถทหาร (`ltv_humvee`, `military_truck`, `fuel_logistics`, `apc_wheeled`, `ifv_wheeled`, `mrap`, `mbt_tank`, `ifv_apc_tracked`, `sph_artillery`, `mlrs_sam`) โดยจงใจใส่ `heavy_construction` เพื่อเป็น Hard-Negative Buffer กันรถแบ็กโฮ/รถตีนตะขาบพลเรือนถูกทายผิดเป็นรถถัง

### 3.2 การออกแบบ Zero Drive Bloat & Data Quality Audit
* ดาวน์โหลดและแตกไฟล์ Dataset ลงพื้นที่ SSD ชั่วคราวของ Colab (`/content/data`) แล้วเก็บเฉพาะโค้ดและน้ำหนักโมเดล (`best.pt`) บน Google Drive
* ระบบ `[AUDIT]` ใน Cell 2.4 ตรวจสอบก่อนเริ่มเทรนทุกครั้ง: Image-Label alignment (`unmatched_imgs=0`), รูปแบบ OBB 9 คอลัมน์ (`bad_cols={}`), และปฏิเสธ HBB 5 คอลัมน์อัตโนมัติ (สามารถดักจับ Roboflow `military-drone-detection` ซึ่งเป็นคลาสเครื่องบิน/โดรนได้ก่อนเสียโควตา GPU)

### 3.3 การตั้งค่าการเทรน `YOLO11s-OBB` (Cell 3.1)
* **โมเดล & ความละเอียด:** `yolo11s-obb.pt`, `imgsz=1024`, `batch=8`, `epochs=30`, `amp=True`, `patience=20`
* **Drone RGB Augmentations:** `degrees=180.0` (หมุนครบรอบ 360°), `scale=0.6`, `mosaic=1.0`, `copy_paste=0.3`, `hsv_h=0.015`, `hsv_s=0.5`, `hsv_v=0.4`

---

## 4. ผลการทดลองจริง (Experimental Results)

### 4.1 ผล Data Audit (VEDAI 512)
* **ภาพ RGB (`*_co.png`):** 1,246 ภาพ | **จำนวน OBB ทั้งหมด:** 3,531 กล่อง (`civilian_light`: 3,034, `civilian_heavy`: 497)
* **การแบ่งชุดข้อมูล:** Train `1,060` ภาพ / Val `186` ภาพ (`unmatched_imgs=0`, `bad_cols={}`, `hbb_rejected=0`)

### 4.2 ผลการเทรน `YOLO11s-OBB` (`results.csv`)

| Epoch | เวลาสะสม | Train Box Loss | Train Cls Loss | Precision | Recall | **mAP50** | **mAP50-95** |
| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| 1 | 1.1 นาที | 1.310 | 3.372 | 0.467 | 0.640 | 0.606 | 0.266 |
| 10 | 10.6 นาที | 1.122 | 0.905 | 0.777 | 0.753 | 0.799 | 0.384 |
| 20 | 21.0 นาที | 1.026 | 0.750 | 0.793 | 0.812 | 0.818 | 0.395 |
| **24 (Best 50-95)** | 24.4 นาที | 1.061 | 0.704 | 0.850 | 0.744 | 0.839 | **0.425** |
| **25 (Best 50)** | 25.3 นาที | 1.061 | 0.698 | 0.820 | 0.807 | **0.853** | 0.410 |
| 30 (Final) | 29.4 นาที | 1.001 | 0.637 | **0.862** | 0.791 | 0.841 | 0.413 |

![Training Curves](assets/results.png)

![Normalized Confusion Matrix](assets/confusion_matrix_normalized.png)

![Validation OBB Predictions](assets/val_batch0_pred.jpg)

### 4.3 ผล Cross-Domain Video Tracking (Mixkit Highway Aerial Full HD)
* **อินพุต:** `mixkit-highway-with-cars-in-an-overhead-aerial-view-49853-full-hd.mp4` (1920×1080, 339 เฟรม)
* **Backend:** `best.pt` (`yolo11s-obb`) + `BoT-SORT` (`sparseOptFlow`) + `MockSpeciesClassifier`
* **ผลลัพธ์ก่อนปรับ P2 (`tracks_summary.csv`):**
  * พบทั้งหมด **69 unique tracks** โดยมี Track ยาวที่เกาะรถต่อเนื่องได้ดีมาก เช่น Track `107` (108 เฟรม), `93` (98 เฟรม), `69` & `70` (94 เฟรม), `2` (81 เฟรม), `92` (70 เฟรม), `129` (69 เฟรม)
  * **ปัญหาที่ตรวจพบ:** มี 1-frame flicker tracks จำนวน **26 / 69 tracks (37.7%)**, มีบาง Track ที่ `coarse_name` ใน CSV ไม่ตรงกับ `fine_species` (เช่น Track `65`: `civilian_light` คู่กับ `truck_cargo`) และบาง Track ยาวๆ ไม่ผ่านเกณฑ์ sharpness `30.0`

![Sample Tracked Frame](assets/tracked_frame_sample.jpg)

---

## 5. การปรับปรุงระบบหลังวิเคราะห์ผล (P2 Hardening — เสร็จสิ้น 8 ธ.ค.)

จากการวิเคราะห์ `tracks_summary.csv` ได้ดำเนินการแก้ไขในโค้ด Local พร้อมเพิ่ม Unit Tests ครบ **12 / 12 tests**:
1. **แก้ `coarse_name` ↔ `fine_species` Consistency:**
   * ใน `TemporalVotingAggregator.get_decision()` (`species_classifier.py`) เมื่อ `is_locked=True` ให้ดึง `coarse_name` จาก `taxonomy.fine_to_coarse[best_sp]` โดยตรง
   * ใน `_TrackLifecycle` (`video_pipeline.py`) เก็บ `coarse_counts` (Majority Vote ทั้ง Track) แทนการบันทึกเฉพาะคลาสของเฟรมสุดท้าย
2. **กรอง Noise Tracks & ปรับจูนเกณฑ์มุมสูง (`configs/pipeline.yaml`):**
   * เพิ่ม `output.min_track_frames: 3` สำหรับกรอง 1–2 frame flicker tracks ออกจาก CSV Summary และ `unique_tracks`
   * ปรับ `detector.conf: 0.25 -> 0.35`, `classifier.min_crop_px: 24 -> 20`, `classifier.min_sharpness: 30.0 -> 15.0`

---

## 6. ข้อจำกัดและแผนงานระยะถัดไป (Phase 2)
1. **เติม Dataset รถทหารมุมมองโดรน (OBB):** คัดกรอง Dataset ที่มีคลาสภาคพื้นดินจริง (`tank`, `apc`, `ifv`, `artillery`, `military_truck`, `humvee`) เพื่อเติม 4 คลาสทหารให้ครบ 6 Coarse Classes แล้วเทรน 60–100 Epochs
2. **เทรน Species Classifier (`ConvNeXt-Tiny`):** สกัด Upright Crops (128×128) จาก Dataset 6 คลาส ผนวกกับชุดภาพรถทหารเพื่อแทนที่ `MockSpeciesClassifier`
3. **Hybrid Hosting:** เก็บโค้ด/เอกสารบน **GitHub (Private)** และเก็บ Weights (`best.pt`, `species_convnext_tiny.pt`) + Curated Datasets บน **Hugging Face Hub (Private)**

---

## 7. เอกสารอ้างอิงและลิขสิทธิ์ชุดข้อมูล (References & Dataset Copyrights)

1. **VEDAI (Vehicle Detection in Aerial Imagery):**
   * **แหล่งที่มา:** https://downloads.greyc.fr/vedai/
   * **ลิขสิทธิ์และเงื่อนไขการใช้งาน:** © Sébastien Razakarivony & Frédéric Jurie (GREYC Laboratory, Université de Caen Normandie / CNRS) — อนุญาตให้ใช้งานเฉพาะเพื่อ **การวิจัยทางวิชาการ การทดลองส่วนบุคคล และการเรียนการสอน** (ไม่อนุญาตให้ใช้งานเชิงพาณิชย์/อุตสาหกรรมโดยไม่ได้รับอนุญาต)
   * **การอ้างอิง (Citation):** Razakarivony, S., & Jurie, F. (2016). *Vehicle detection in aerial imagery: A small target detection benchmark*. Journal of Visual Communication and Image Representation, 34, 187–203.
2. **วิดีโอทดสอบทางด่วนมุมสูง (Mixkit Stock Video):**
   * **ไฟล์อ้างอิง:** `mixkit-highway-with-cars-in-an-overhead-aerial-view-49853-full-hd.mp4`
   * **ลิขสิทธิ์:** Mixkit (Envato) — [Mixkit Stock Video Free License](https://mixkit.co/license/#videoFree) (ไม่แจกจ่ายไฟล์วิดีโอต้นฉบับใน Repository นี้)
3. **ชุดข้อมูล OBB ที่รองรับใน Mapper (Phase 2):**
   * **DOTA:** Xia et al. (CVPR 2018) / Ding et al. (IEEE TPAMI 2021)
   * **FAIR1M:** Sun et al. (ISPRS JPRS 2022)
