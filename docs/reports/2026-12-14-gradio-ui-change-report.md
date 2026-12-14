# รายงานการเปลี่ยนแปลง: Local Gradio UI สำหรับ 2-Stage OBB & Species Tracking

**วันที่จัดทำ:** 14 ธันวาคม 2026

**ผู้จัดทำ (Agent):** DeepSeek V4.1 Flash Free (OpenCode; model ID: `deepseek-v4.1-flash-free`)

**Commit:** `9fe4b0c` — `feat(ui): add local Gradio 2-stage vehicle tracking evaluator`

**สถานะ:** เสร็จสิ้นข้อ 1 ก่อนเริ่ม Phase 3 Data — ยังไม่ push

---

## 1. ขอบเขตงาน

ตรวจและปิดงาน Gradio UI ที่ค้างอยู่ใน working tree โดยยึดผล Code Review 2 แกน:

- **Standards:** ความสอดคล้องกับโครงสร้าง/สไตล์ของ repo และข้อกำหนดใน `AGENTS.md`
- **Spec:** เทียบกับ stretch goal “สร้าง Local Web Demo สำหรับอัปโหลดวิดีโอ/ภาพทดสอบบนเครื่อง” และ docstring ของ `gradio_app.py`

แก้เฉพาะ **Blocker + Should-fix** รวมเป็น 1 commit สำหรับงาน UI ทั้งหมด

---

## 2. ไฟล์ที่แก้ไข / เพิ่ม

| ไฟล์ | ประเภท | สิ่งที่เปลี่ยน |
|---|---|---|
| `src/vehicle_detection/app/gradio_app.py` | **เพิ่มใหม่** | Gradio UI, PipelineManager (cache + VRAM release), H.264 transcode, CSV summary, HF download, error handling, `gr.Video` normalization |
| `src/vehicle_detection/app/__init__.py` | **เพิ่มใหม่** | Lazy export `build_demo` / `main` เพื่อลด import side effects ตอนรัน `python -m vehicle_detection.app.gradio_app` |
| `tests/test_gradio_app.py` | **เพิ่มใหม่** | Tests สำหรับ UI helpers, mock smoke, empty weights guard, HF path preservation |
| `src/vehicle_detection/classifier/species_classifier.py` | แก้ไข | Batched inference + AMP, `max_batch_size`, `reset()`, base batch API, FP16 default เป็น `False` สำหรับ CLI |
| `src/vehicle_detection/classifier/__init__.py` | แก้ไข | Export `MAX_CLASSIFIER_BATCH_SIZE` |
| `src/vehicle_detection/pipeline/video_pipeline.py` | แก้ไข | ต่อ Stage-2 batching เข้า `process_frame`, `reset_tracking_state()`, sanitize output stem สำหรับชื่อไฟล์จาก browser upload |
| `src/vehicle_detection/detector/obb_detector.py` | แก้ไข | `reset_tracker()`, เลือก `quantize=16` แทน `half` บน Ultralytics ≥ 8.4, บังคับ FP32 บน CPU |
| `configs/pipeline.yaml` | แก้ไข | เอกสาร `half: false` (CLI default) และ `max_batch_size: 32` |
| `pyproject.toml` | แก้ไข | `ui` extra (`gradio`, `huggingface_hub`, `imageio-ffmpeg`) และ script `vehicle-ui` |
| `README.md` | แก้ไข | วิธีติดตั้ง/เปิด Local Web UI และตำแหน่ง output |
| `tests/test_pipeline_smoke.py` | แก้ไข | Test ยืนยันว่า Stage-2 crops ถูกรวมเป็น batch เดียวต่อเฟรม |

---

## 3. Blocker / Should-fix ที่ปิดแล้ว

| ปัญหาที่พบ | การแก้ไข |
|---|---|
| `run_inference_job` ไม่มี `except` — error หลุดเป็น Gradio traceback | ครอบด้วย `try/except` คืนข้อความภาษาไทย + `mgr.clear()` เพื่อโหลดโมเดลใหม่รอบถัดไป |
| ช่อง Stage-1 weights ว่างแล้ว `Path("")` ผ่าน guard | เช็ก `not detector_weights.strip()` ก่อน `Path(...).exists()` |
| HF download ล้มแล้วล้าง path เดิมที่ pre-fill ไว้ | คง path เดิมเมื่อ skip/error และคืนข้อความสถานะแทนการลบ |
| Stage-2 batching ถูกประกาศใน docstring แต่ไม่ได้ต่อเข้า pipeline | `process_frame` รวม crop ของทุก track ที่ถึงรอบในเฟรมเดียว แล้วเรียก `predict_probs_batch` ครั้งเดียว (แบ่ง chunk ตาม `max_batch_size`) |
| `max_batch_size` ไม่ถึง runtime | ส่ง `classifier_max_batch_size` จาก `run_inference_job` → overrides → classifier |
| FP16 default หลุดไปกระทบ CLI | CLI/config ใช้ FP32 เป็น default; UI override เป็น FP16 เฉพาะ CUDA |
| Ultralytics 8.4 เตือน `half` deprecated | `_resolve_precision_kwargs()` เลือก `quantize=16` อัตโนมัติเมื่อมี `DEFAULT_CFG.quantize` |
| CPU path เคยส่ง `half=True` | ตรวจ device/`torch.cuda.is_available()` แล้วปิด FP16 บน CPU |
| `PipelineManager` แตะ private state (`_lifecycles`, `aggregator`, `model.predictor`) | เพิ่ม `reset_tracking_state()`, `aggregator.reset()`, `detector.reset_tracker()` |
| `gr.Video` อาจคืน dict/file-like ไม่ใช่ string | เพิ่ม `_normalize_video_path()` รองรับ str/Path/dict/file-like |
| Device radio โชว์ `cuda:0` แม้เครื่องไม่มี GPU | สร้าง choices ตาม CUDA ที่ตรวจพบจริง |
| `--share` ขัดกับ requirement local-only | ลบ `--share` ออกจาก CLI |
| `ui` extra ขาด `huggingface_hub` | เพิ่ม dependency แล้ว |
| Test ffmpeg ขึ้นกับ environment เกินไป | เปลี่ยนเป็น assert ว่า path ที่คืนมีอยู่จริง หรือเป็น `None` |
| `mgr.clear()` ใน test อยู่นอก `finally` | ย้ายเข้า `finally` |

---

## 4. การตรวจสอบและผลลัพธ์

### 4.1 Unit tests

```powershell
python -m compileall -q src tests
python -m pytest -q -ra
```

ผลลัพธ์: **27 passed** (ใช้เวลา ~5.4s)

### 4.2 Real 2-Stage GPU smoke (RTX 3050 Laptop 6GB)

- Video: `vid/53902-476396222.mp4`
- Weights: `VehicleDetection_Runs/obb/coarse_6cls_v2_mil/weights/best.pt` + `VehicleDetection_Runs/classifier/species_convnext_tiny.pt`
- 30 เฟรม, `imgsz=1024`, `device=cuda:0`

ผลลัพธ์:

| รายการ | ค่า |
|---|---|
| เวลารวม | 11.9s |
| Frames | 30 |
| Unique Tracks | 18 |
| Avg FPS | 4.91 |
| VRAM สูงสุด (torch allocated) | 238.7 MB |
| Video output | H.264, 1920×1080, `yuv420p`, 30 frames |
| Warning `half is deprecated` | ไม่พบ |

### 4.3 UI E2E (Gradio 6.33.0)

ทดสอบบน `http://127.0.0.1:7861` ด้วยคลิป `runs/verify_ui/smoke_clip.mp4` (24 เฟรม):

- Run รอบแรก: 3 tracks, H.264, ตาราง Class/Species + Per-Track + ลิงก์ CSV/JSONL ครบ
- กด **Unload Models & Clear VRAM** → หน่วยความจำ GPU ลดจาก **2188 → 1966 MiB**
- Run รอบสองหลัง clear → โหลดโมเดลใหม่และทำงานได้ปกติ
- กด Run โดยไม่มีวิดีโอ → ขึ้น `กรุณาอัปโหลดคลิปวิดีโอก่อนเริ่มทดสอบครับ` ไม่มี traceback
- Browser console errors: **0**
- `ffprobe` ไฟล์ผลลัพธ์ UI: `codec_name=h264`, `pix_fmt=yuv420p`, `nb_frames=24`

### 4.4 ขอบเขต commit

- 11 ไฟล์, `+1120 / −44`
- ไม่มี `docs/handoff/`, `docs/notes/`, หรือ `runs/` ถูก stage
- ยังไม่ push

---

## 5. สิ่งที่ยังไม่แก้ / ความเสี่ยงที่เหลือ

1. **ยังไม่มี image upload** — stretch goal ระบุ “วิดีโอ/ภาพทดสอบ” แต่ UI รองรับเฉพาะวิดีโอ; หากต้องการภาพนิ่งต้องเพิ่ม tab/handler แยก
2. **Run directory สะสม** — `runs/gradio_ui/run_*` ไม่มี retention/cleanup; ควรเพิ่มนโยบายลบรอบเก่าหรือเก็บ N ล่าสุด
3. **HF private download** — ทดสอบเฉพาะเส้นทาง skip/import และ path preservation ยังไม่ได้ทดสอบดาวน์โหลดจริงจาก private repo ผ่าน network
4. **Gradio version range** — ทดสอบจริงบน 6.33.0 แต่ `pyproject` ประกาศ `gradio>=4.0.0`; ควรทดสอบซ้ำหรือ pin range ก่อน release
5. **Species ยังไม่ lock บนคลิปสั้น** — คลิป 24 เฟรมที่ `interval_frames=5`, `min_votes=2` ยังไม่ล็อก species; เป็นเรื่องข้อมูล/threshold ไม่ใช่บั๊ก UI
6. **Code quality ที่ยังเป็น judgement call** — `run_inference_job` คืน tuple 6 ค่า, `gradio_app.py` รวมหลายหน้าที่ในไฟล์เดียว; ยังไม่ refactor เป็น dataclass/แยก module

---

## 6. วิธีเปิดใช้งาน

```powershell
pip install -e ".[ml,ui]"
vehicle-ui --port 7860
```

เปิด `http://127.0.0.1:7860` แล้วอัปโหลดคลิป, ตรวจ/แก้ weight paths, กด **Run 2-Stage Tracking**
ผลลัพธ์จะอยู่ใน `runs/gradio_ui/run_*` (MP4 H.264, CSV, JSONL)

---

## 7. หมายเหตุสำหรับ Phase ถัดไป

- งาน UI ปิดที่ commit `9fe4b0c` แล้ว; การทดสอบจริงใช้ RTX 3050 และ Gradio 6.33
- ห้าม commit `docs/handoff/` และ `docs/notes/` ตาม `AGENTS.md`
- Phase 3 Data สามารถเริ่มได้โดยไม่ต้องแก้ UI เพิ่ม เว้นแต่จะเพิ่ม image upload หรือ retention ของ run dirs
