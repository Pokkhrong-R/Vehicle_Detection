# รายงานผลการทดลองและสถาปัตยกรรมระบบต้นแบบ: การตรวจจับ ติดตาม และจำแนกยานพาหนะมุมมองโดรน (VehicleDetection Phase 1 Baseline)

**วันที่จัดทำ:** 8 ธันวาคม 2026 *(อัปเดต Phase 2 Pipeline: 9 ธันวาคม 2026 | อัปเดตผล Phase 2 Completion & HF Release: 10 ธันวาคม 2026)*  
**ชุดข้อมูลต้นแบบ:** `VEDAI 512` (1,246 ภาพ RGB มุมมองทางอากาศ, 3,531 OBB instances — Civilian Baseline) → ขยายสู่ **5 แหล่งข้อมูล (9,389 ภาพ, 125,103 OBBs)** ใน Phase 2  
**สภาพแวดล้อมการเทรน:** Google Colab (`Tesla T4 16GB` สำหรับ Phase 1 Baseline / `NVIDIA L4 22GB` สำหรับ Phase 2 Full 6-Class)  
**โฟลเดอร์ผลลัพธ์อ้างอิง:** `VehicleDetection_Runs/obb/coarse_6cls_v1`, `coarse_6cls_v2_mil` และ `VehicleDetection_Runs/track_out`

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

## 5. การปรับปรุงระบบหลังวิเคราะห์ผล (P2 Hardening — เสร็จสิ้น 8–9 ธ.ค.)

จากการวิเคราะห์ `tracks_summary.csv` ได้ดำเนินการแก้ไขในโค้ด Local พร้อมเพิ่ม Unit Tests ครบ **20 / 20 tests** (รวม Data Pipeline Tests):
1. **แก้ `coarse_name` ↔ `fine_species` Consistency:**
   * ใน `TemporalVotingAggregator.get_decision()` (`species_classifier.py`) เมื่อ `is_locked=True` ให้ดึง `coarse_name` จาก `taxonomy.fine_to_coarse[best_sp]` โดยตรง
   * ใน `_TrackLifecycle` (`video_pipeline.py`) เก็บ `coarse_counts` (Majority Vote ทั้ง Track) แทนการบันทึกเฉพาะคลาสของเฟรมสุดท้าย
2. **กรอง Noise Tracks & ปรับจูนเกณฑ์มุมสูง (`configs/pipeline.yaml`):**
   * เพิ่ม `output.min_track_frames: 3` สำหรับกรอง 1–2 frame flicker tracks ออกจาก CSV Summary และ `unique_tracks`
   * ปรับ `detector.conf: 0.25 -> 0.35`, `classifier.min_crop_px: 24 -> 20`, `classifier.min_sharpness: 30.0 -> 15.0`
3. **ผล Re-Verification หลังแก้ P2 บนคลิป Mixkit Full HD (9 ธ.ค.):**
   * ประมวลผล `339` เฟรม @ `7.7 Avg FPS`, เหลือ **`39` unique tracks** (ลดลงจาก `69` เพราะตัด noise tracks สั้นกว่า 3 เฟรมออกได้ **100%**, `MIN_FRAME_COUNT=3`)
   * ความสอดคล้องระหว่าง `coarse_name` กับ `fine_species` เป็น **`100%`** (`civilian_heavy`↔`truck_cargo`: 17 locked + 3 unlocked; `civilian_light`↔`sedan`: 14 locked + 5 unlocked)

---

## 6. การอัปเกรดสู่ Phase 2 (อัปเดต 9 ธ.ค. 2026): Multi-Source Datasets & เทคนิคที่เพิ่มเข้ามา

### 6.1 การปรับโครงสร้าง Taxonomy เป็น 6 คลาสหลักสมดุล (`configs/taxonomy.yaml`)
* **ยุบ `armored_wheeled` + `armored_tracked` → `armored_vehicle`:** ชุดข้อมูลรถทหารสาธารณะจำนวนมากติดป้ายรวมเป็น `AFV` หรือ `APC/IFV` ซึ่งไม่สามารถจำแนกล้อยาง/ตีนตะขาบจากมุมสูงได้แน่นอน การยุบเป็นกลุ่มเดียวใน Stage 1 ช่วยตัด Label Noise แล้วค่อยส่งต่อให้ Stage 2 Classifier แยกสายพันธุ์ละเอียด (`mbt_tank`, `mrap`, `apc_wheeled`, `ifv_apc_tracked`)
* **ยกระดับ `heavy_construction` เป็นคลาสที่ 6 ใน Stage 1:** แยกรถขุด/รถแทรกเตอร์/รถวิศวกรรมออกมาอย่างชัดเจน เพื่อเป็น **Explicit Hard-Negative Buffer** ลดอาการโมเดลจำสับสนระหว่างรถก่อสร้างตีนตะขาบกับรถถัง (`armored_vehicle`)

### 6.2 ชุดข้อมูล 5 แหล่งที่ใช้ประกอบ Phase 2 Dataset (`configs/datasets.yaml`)

| แหล่งข้อมูล | กลุ่ม | แหล่งที่มา / รูปแบบเดิม | จำนวนภาพดิบ | การจัดการก่อนรวม |
| :--- | :---: | :--- | :---: | :--- |
| **`vedai_512`** | A (พลเรือน) | GREYC URL / OBB | 1,246 | ใช้ทั้งหมด (RGB `*_co.png`) |
| **`fair1m`** | A (พลเรือน + รถหนัก) | Hugging Face (`blanchon/FAIR1M`) / XML OBB | 1,733 | เขียน `parse_fair1m_xml` ตัดจุดปิดซ้ำจุดที่ 5 ใน `<points>` |
| **`aerial_vehicle_obb`** | A (พลเรือน + รถขุด) | Kaggle (`redzapdos123/aerial-vehicle-obb-dataset`) / OBB | 29,125 | สุ่มตัดยอด `max_images: 3000` (`seed=42`) กันภาพพลเรือนท่วม |
| **`mv_detection_fecl`** | B (ทหาร) | Roboflow (`mvddetection/mv_detection-fecl`) / 5-col HBB | 3,031 | แปลง HBB→OBB ด้วย SAM2.1 (`kept 3,610 OBB`, `masked 1,603 imgs`) |
| **`mil_det`** | B (ทหาร) | Roboflow (`uavmildec/mil-det`) / 5-col HBB + 14 Polygon | 9,800 | แปลง HBB→OBB ด้วย SAM2.1 + แปลง 14 polygon ตรงด้วย `cv2.minAreaRect` (`kept 5,757 OBB`, `masked 2,038 imgs`) |

*(หมายเหตุ: `mvrsd_dataset` ถูกปิด `enabled: false` เนื่องจากโปรเจกต์ต้นทางบน Roboflow ไม่มี exported version ให้ดึงผ่าน API)*

* **ผลลัพธ์ชุดข้อมูลรวม Phase 2 หลัง Assemble & Dedup (`Cell 2.4`):**
  * จำนวนภาพรวม **9,389 ภาพ** (`7,511 train` / `1,408 val` / `470 test`) | **125,103 OBB objects** ครบทั้ง 6 คลาส (`civilian_light: 103,051`, `civilian_heavy: 15,074`, `armored_vehicle: 4,998`, `military_utility: 908`, `artillery_missile: 553`, `heavy_construction: 519`)
  * ผ่านการตรวจด้วยตาผ่าน `visual_qc_grid.jpg` และสำรองเป็น `processed_obb.tar` (`5.5 GB`) บน Private Hugging Face Dataset (`Pokzy/vehicle-detection-obb-processed`)

### 6.3 เทคนิคที่นำมาใช้เพิ่มและเหตุผล (Techniques & Rationales)

| เทคนิคที่เพิ่มเข้ามา | ทำอะไร | เหตุผลที่ต้องใช้ (Why) |
| :--- | :--- | :--- |
| **SAM2.1 Auto `hbb2obb` (`rfonod/hbb2obb`)** | ใช้ Segment Anything Model 2.1 (`sam2.1_b`) สกัด Mask ภายในกรอบ HBB แล้วครอบเป็น OBB 9 คอลัมน์ | ชุดข้อมูลรถทหารมุมมองโดรนส่วนใหญ่มีแต่กรอบสี่เหลี่ยมตรง (HBB) หากนำไปปนกับ OBB ตรงๆ จะทำให้โมเดลทายมุมเอียงเพี้ยน |
| **Post-Filter + Genuine `0°/90°` Preservation** | คัดทิ้งกล่องที่ `min_side_px < 20`, `area_ratio` นอก `[0.15, 1.35]` และคัดทิ้งเฉพาะ exact HBB fallback | ป้องกัน Mask ที่หดตัวหรือล้นกรอบของ SAM เข้าไปปนเปื้อน ขณะเดียวกันไม่เผลอลบรถที่จอดแนวตั้ง/แนวนอน (`0°/90°`) จริงๆ |
| **Missing-Label Guard (`mask_objects`)** | ถมทับ (mask) พื้นที่ของกล่องที่ถูกคัดทิ้งบนภาพต้นฉบับแทนที่จะลบแค่บรรทัด label | หากลบ label ทิ้งเฉยๆ แต่ตัวรถยังอยู่บนภาพ YOLO จะลงโทษว่าเป็น **Background (False Negative)** ทำให้ Recall ของรถขนาดเล็กตกฮวบ |
| **pHash Deduplication (`Hamming ≤ 4`) + Seeded Cap** | ตรวจจับและลบภาพซ้ำ/ใกล้เคียงข้ามชุดข้อมูล + สุ่มจำกัดจำนวนภาพพลเรือน (`seed=42`) | ป้องกัน **Data Leakage** ระหว่าง Train/Val/Test และป้องกันคลาสพลเรือนมีสัดส่วนท่วมคลาสรถทหารจนโมเดลเรียนรู้รถทหารได้ไม่ดี |
| **Drive Chunk Checkpointing + Private HF Fast-Pull** | บันทึกผลแปลง SAM ลง Drive ทีละ 500 ภาพ และแพ็ก `processed_obb.tar` ขึ้น Private HF | กัน Colab ตัด session กลางทางตอนรัน SAM และทำให้รอบเทรนใหม่ (เช่น สลับจาก T4 → L4) ดึงชุดข้อมูลพร้อมเทรนได้ใน ~1–2 นาทีโดยไม่ต้องรัน SAM ซ้ำ |
| **Stage 2 Imbalance-Aware Training (`Cell 4.1`)** | กรองคลาสที่มี train `< 15` (`MIN_TRAIN_SAMPLES=15`), ใช้ **`WeightedRandomSampler` (`1 / √count`)** + `SAMPLES_PER_EPOCH=10000`, `CosineAnnealingLR` และเซฟ checkpoint จาก **Macro-F1** | ชุด crops ที่สกัดได้มีความเหลื่อมล้ำสูงมาก (`sedan` 77.7% ของ train และ 80.5% ของ val) การใช้ `1/√count` ช่วยดันคลาสรถทหารโดยไม่ overfit รุนแรงเหมือน `1/count` และการวัดด้วย **Macro-F1** แทน Raw Accuracy ทำให้เลือกโมเดลที่แม่นทุกสายพันธุ์จริง ไม่ใช่ทายแต่ `sedan` |

### 6.4 ผลการทดลอง Phase 2 Completion (อัปเดต 10 ธ.ค. 2026)

#### 1) Stage 1 OBB Detector (`coarse_6cls_v2_mil` — `yolo11m-obb`, `imgsz=1024`, 50 Epochs บน NVIDIA L4)
* **Validation (Best Epoch 49 — ช่วง `close_mosaic=10`):** `Precision = 0.7532` | `Recall = 0.5762` | **`mAP50 = 0.6508`** | **`mAP50-95 = 0.3463`**
* **Test Split (`EVAL_SPLIT = 'test'`):** Overall `Precision = 0.7286` | `Recall = 0.5627` | **`mAP50 = 0.6146`** | **`mAP50-95 = 0.3489`**

| Class (`test` split) | Precision | Recall | **mAP50** | **mAP50-95** | ข้อสังเกต |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `civilian_light` | 0.9217 | 0.8539 | **0.9151** | 0.5001 | แข็งแรงมาก |
| `armored_vehicle` | 0.8919 | 0.8304 | **0.8901** | 0.5186 | แข็งแรงมาก (รถถัง/ยานเกราะ) |
| `military_utility` | 0.8067 | 0.6000 | **0.6990** | 0.4473 | ดี |
| `civilian_heavy` | 0.7731 | 0.5476 | **0.6534** | 0.3696 | ดี |
| `artillery_missile` | 0.4672 | 0.2857 | **0.2730** | 0.1329 | ตัวอย่างน้อย (553 boxes รวมทุก split) |
| `heavy_construction` | 0.5107 | 0.2586 | **0.2567** | 0.1251 | ตัวอย่างน้อย (519 boxes รวมทุก split) |

* **เปรียบเทียบ Phase 1 (`coarse_6cls_v1`) vs Phase 2 (`coarse_6cls_v2_mil`):**

| Run | ชุดข้อมูล | Epochs | Best Ep | Best Val mAP50 | Best Val mAP50-95 | Precision | Recall |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| `coarse_6cls_v1` | VEDAI 512 (2 คลาสพลเรือน) | 30 | 25 | 0.8531 | 0.4098 | 0.8203 | 0.8069 |
| `coarse_6cls_v2_mil` | 5 แหล่งรวม (ครบ 6 คลาส + ทหาร) | 50 | 49 | 0.6508 | 0.3463 | 0.7532 | 0.5762 |

#### 2) Stage 2 Fine-Grained Species Classifier (`ConvNeXt-Tiny`, 25 Epochs, 8 Active Classes)
* **Overall Validation:** **`Best Macro-F1 = 0.7252`** | **`Val Acc = 96.48%`** | **`Balanced Acc = 71.48%`** *(กรองคลาสที่มี train < 15 ได้แก่ `ltv_humvee`, `suv_van` ออกอัตโนมัติ)*

| Species Class | Precision | Recall | **F1** | Val Support |
| :--- | :---: | :---: | :---: | :---: |
| `sedan` | 0.986 | 0.987 | **0.987** | 4,099 |
| `mbt_tank` | 0.929 | 0.972 | **0.950** | 363 |
| `truck_cargo` | 0.866 | 0.873 | **0.870** | 379 |
| `military_truck` | 0.827 | 0.795 | **0.811** | 132 |
| `mlrs_sam` | 0.723 | 0.829 | **0.773** | 41 |
| `sph_artillery` | 0.786 | 0.647 | **0.710** | 17 |
| `mrap` | 0.818 | 0.614 | **0.701** | 44 |
| `heavy_construction` | 0.000 | 0.000 | **0.000** | 11 |

> **ข้อสังเกต:** 7 คลาสยานพาหนะ/รถทหารทั้งหมดทำคะแนนเฉลี่ยได้ **~0.829 F1** (โดยเฉพาะ `mbt_tank` ได้ `0.950 F1` ที่ Recall `97.2%`) มีเฉพาะ `heavy_construction` ที่มีเพียง 20 train / 11 val crops ที่ยังไม่เพียงพอให้โมเดลเรียนรู้

#### 3) End-to-End Video Tracking (Real 2-Stage Pipeline) & Model Release
* **Mixkit Highway Full HD (`best.pt` + `species_convnext_tiny.pt`):** ตรวจพบ **35 unique tracks**, `frame_count < 3 = 0` (`min=4`, `max=91`), **`33 / 35` tracks ล็อกเป็น `sedan`** (`species_locked=True`, `conf=1.0`, ตรงกับ `coarse_name=civilian_light` 100%) ส่วนอีก 2 tracks เป็น track สั้น (~5 เฟรม) ที่ยังไม่ครบ voting window และ **ไม่มี False Positive เป็นรถทหารบนทางด่วนพลเรือนเลย**
* **Private Hugging Face Model Repo:** สำรอง weights และกราฟผลลัพธ์ไว้ที่ `https://huggingface.co/Pokzy/vehicle-detection-phase2-weights` (`obb/coarse_6cls_v2_mil/best.pt` 42.32 MB, `classifier/species_convnext_tiny.pt` 111.38 MB, `results.csv`, `results.png`, `eval_{val,test}_confusion_matrix_normalized.png`)

---

## 7. ข้อจำกัดและแผนงานระยะถัดไป (Phase 3 Roadmap)
1. **เพิ่มข้อมูล 2 คลาสหายาก (`artillery_missile` & `heavy_construction`):** เติมภาพมุมสูงและ crops สำหรับ `heavy_construction` (แก้ F1=`0.000` ใน Stage 2) และ `artillery_missile` (ดัน mAP50 จาก `0.273`)
2. **ทดสอบฟุตเทจโดรนที่มีรถทหารและรถก่อสร้างจริง:** ตรวจวัด ID-switch, Temporal Voting stability และความแม่นยำการแยก `armored_vehicle` vs `heavy_construction` บนคลิปจริง
3. **Deployment & Inference Optimization (Stretch):** Export ONNX FP16 / TensorRT เมื่อต้องการ deploy บน Edge/ONNXRuntime, ทำตาราง Benchmark FPS/VRAM และเพิ่มโหมด Inference-Only ที่ดึง weights ตรงจาก Private Hugging Face Hub

---

## 8. เอกสารอ้างอิงและลิขสิทธิ์ชุดข้อมูล (References & Dataset Copyrights)

1. **VEDAI (Vehicle Detection in Aerial Imagery):**
   * **แหล่งที่มา:** https://downloads.greyc.fr/vedai/
   * **ลิขสิทธิ์และเงื่อนไขการใช้งาน:** © Sébastien Razakarivony & Frédéric Jurie (GREYC Laboratory, Université de Caen Normandie / CNRS) — อนุญาตให้ใช้งานเฉพาะเพื่อ **การวิจัยทางวิชาการ การทดลองส่วนบุคคล และการเรียนการสอน** (ไม่อนุญาตให้ใช้งานเชิงพาณิชย์/อุตสาหกรรมโดยไม่ได้รับอนุญาต)
   * **การอ้างอิง (Citation):** Razakarivony, S., & Jurie, F. (2016). *Vehicle detection in aerial imagery: A small target detection benchmark*. Journal of Visual Communication and Image Representation, 34, 187–203.
2. **FAIR1M (Fine-Grained Object Recognition in High-Resolution Remote Sensing Imagery):**
   * **แหล่งที่มา:** Hugging Face `blanchon/FAIR1M` (Sun et al., ISPRS JPRS 2022)
3. **Aerial Vehicle OBB Dataset (Kaggle):**
   * **แหล่งที่มา:** `redzapdos123/aerial-vehicle-obb-dataset` (Kaggle)
4. **Military Vehicle Aerial Datasets (Roboflow):**
   * **`mv_detection-fecl`:** Roboflow Workspace `mvddetection`
   * **`mil-det`:** Roboflow Workspace `uavmildec`
5. **HBB-to-OBB Conversion Tooling:**
   * **`rfonod/hbb2obb`** (SAM2.1-based Automatic HBB to OBB Converter): https://github.com/rfonod/hbb2obb
6. **วิดีโอทดสอบทางด่วนมุมสูง (Mixkit Stock Video):**
   * **ไฟล์อ้างอิง:** `mixkit-highway-with-cars-in-an-overhead-aerial-view-49853-full-hd.mp4`
   * **ลิขสิทธิ์:** Mixkit (Envato) — [Mixkit Stock Video Free License](https://mixkit.co/license/#videoFree) (ไม่แจกจ่ายไฟล์วิดีโอต้นฉบับใน Repository นี้)
7. **DOTA (รองรับใน Mapper):**
   * Xia et al. (CVPR 2018) / Ding et al. (IEEE TPAMI 2021)
