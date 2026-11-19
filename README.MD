# 🦺 PPE Detection — Deteksi APD Real-Time dengan YOLOv8

Deteksi helm, masker, rompi safety, sarung tangan, dan kacamata pelindung secara
real-time, lengkap dengan logika pelanggaran per-orang (bukan per-box),
stabilisasi alarm (consecutive frames + cooldown per track), logging CSV,
dan opsi notifikasi Telegram.

## Struktur Proyek

```
ppe-detection/
├── configs/
│   ├── data.yaml            # kelas & path dataset
│   └── zones.yaml           # aturan APD wajib per zona
├── datasets/
│   ├── raw/                 # dataset hasil download (images/ + labels/)
│   └── ppe/                 # output split train/val/test
├── src/
│   ├── prepare_dataset.py
│   ├── train.py
│   ├── evaluate.py
│   ├── predict.py
│   ├── violation_logic.py
│   └── export_model.py
├── app/streamlit_app.py
├── tests/test_violation_logic.py
├── runs/                    # output training & prediksi
├── requirements.txt
└── README.md
```

## Instalasi

```bash
python -m venv .venv && source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
# Verifikasi GPU (opsional):
python -c "import torch; print(torch.cuda.is_available())"
```

## Tahap 1 — Dataset

**Sumber rekomendasi:**
- Roboflow Universe: cari "PPE Detection", "Construction Safety", "Safety Vest Detection".
- Kaggle: *Construction Site Safety Image Dataset* (berisi helmet/no_helmet/vest/no_vest/person).
- Untuk `mask/no_mask`: dataset publik seperti **Mask Wearing Dataset** (Kaggle/Roboflow).
- Untuk `gloves`/`goggles`: label sendiri (sering tidak tersedia publik).

**Menggabungkan & me-remap label dari beberapa dataset:**
1. Unduh tiap dataset dalam format YOLO, taruh di folder terpisah.
2. Samakan urutan kelas ke skema 0–8 kita, lalu remap class id lama → baru.
   Contoh (script kecil, jalankan sekali):

```python
# remap.py — ubah class id dataset luar ke skema kita
mapping = {0: 1, 1: 2, 2: 5, 3: 6, 4: 0}  # mis. helmet,no_helmet,vest,no_vest,person -&gt; id baru
from pathlib import Path
for lbl in Path("datasets/raw/labels").glob("*.txt"):
    out = []
    for line in lbl.read_text().splitlines():
        c, *rest = line.split()
        if int(c) in mapping:
            out.append(f"{mapping[int(c)]} {' '.join(rest)}")
    lbl.write_text("\n".join(out))
```

3. Gabungkan semua `images/` dan `labels/` ke `datasets/raw/`, jalankan prepare.

**Download via API (Roboflow):**
```bash
export ROBOFLOW_API_KEY=xxxxxxxx
python src/prepare_dataset.py --download-roboflow \
    --workspace &lt;workspace&gt; --project &lt;project&gt; --version 1 \
    --dataset-dir datasets/raw
```

**Validasi + split 70/20/10:**
```bash
python src/prepare_dataset.py --dataset-dir datasets/raw --out-dir datasets/ppe --seed 42
```

**Pelabelan sendiri** (untuk kelas yang kurang):
- **Roboflow Annotate** (paling praktis, ekspor otomatis ke YOLO)
- **CVAT** (self-hosted, bagus untuk tim)
- **LabelImg** (offline, format YOLO langsung)

**Aturan kualitas data:**
- Minimal 300–500 gambar per kelas; kelas pelanggaran (no_*) jangan sampai under-represented.
- Variasi: pencahayaan (siang/malam/lampu sorot), sudut (atas, samping, depan), jarak (close-up → jauh seperti CCTV), latar belakang.
- Hindari label yang saling tumpang tindih berlebihan; pastikan bbox ketat.
- Untuk CCTV: sertakan gambar blur/noise/resize kecil — disesuaikan lewat augmentasi.

**Augmentasi** (sudah tertanam di Ultralytics, dikontrol via hyperparameter):
mosaic, mixup ringan, HSV shift, flip horizontal, scale, blur/noise. Contoh override:
```bash
python src/train.py ... --extra-args mosaic=1.0 mixup=0.1 hsv_h=0.015 blur=0.1
# atau edit langsung di train_args dict pada train.py
```

## Tahap 2 — Training

```bash
# Training standar
python src/train.py --model yolov8s --epochs 100 --imgsz 640 --batch 16 --device 0

# Dataset kecil -&gt; transfer learning (freeze backbone) + focal loss + oversampling
python src/train.py --model yolov8s --freeze-backbone --fl-gamma 1.5 --oversample-min 100

# Resume setelah interupsi
python src/train.py --model yolov8s --resume
```

Output: `runs/detect/train/weights/best.pt` dan `last.pt`, plus plot kurva (loss, PR, confusion matrix) di folder run.

**Class imbalance** ditangani tiga lapis: (1) `--oversample-min` menduplikasi gambar berisi kelas langka, (2) `--fl-gamma` mengaktifkan focal loss, (3) augmentasi mosaic menambah variasi kelas minoritas. Alasannya: kelas `no_helmet`/`no_mask` justru paling kritis — false negative berbahaya, false alarm tinggal di-filter cooldown.

## Tahap 3 — Evaluasi

```bash
python src/evaluate.py --weights runs/detect/train/weights/best.pt --conf 0.25
```
Menghasilkan `runs/evaluate/evaluation_report.json` berisi P/R/mAP50/mAP50-95 per kelas,
confusion matrix kustom, dan peringkat false positive / false negative terbesar.

**Target:** mAP@0.5 ≥ 0.85 **dan** recall `no_helmet`, `no_mask` ≥ 0.85.

## Tahap 4 — Inferensi

```bash
# Webcam
python src/predict.py --source 0 --weights runs/detect/train/weights/best.pt --show
# Video
python src/predict.py --source cctv.mp4 --weights runs/detect/train/weights/best.pt --save
# Folder gambar
python src/predict.py --source datasets/ppe/test/images --weights best.pt --save
# RTSP (CCTV IP)
python src/predict.py --source rtsp://admin:password@192.168.1.10:554/stream --save
```
Warna: 🟩 hijau = person patuh, 🟥 merah = person melanggar, 🟧 oranye = item APD.
FPS real-time di pojok kiri atas. Log pelanggaran: `runs/predict/violations.csv`.

## Tahap 5 — Logika Pelanggaran

Semua aturan di `configs/zones.yaml`:
- **Spatial check**: helm/masker/kacamata wajib di 1/3 atas bbox person (kepala); rompi di 1/3 tengah; sarung tangan di 1/3 bawah. Titik pusat di dalam region **atau** IoU ≥ `min_iou`.
- **Explicit violation** (`no_helmet`) langsung dianggap langgar; item yang tidak ditemukan sama sekali → `missing_&lt;item&gt;`.
- **ByteTrack** (`model.track`) → satu orang satu track ID → alarm tidak berulang; cooldown 10 detik/track.
- **Stabilisasi**: pelanggaran harus aktif 5 frame berturut-turut sebelum alarm.

**Telegram opsional** — di `predict.py` ganti:
```python
notifier = TelegramNotifier(token="123456:ABC...", chat_id="-100xxxxxxxx", enabled=True)
```

## Tahap 6 — Demo App

```bash
streamlit run app/streamlit_app.py
```
Upload gambar/video, atur confidence/IoU lewat slider, lihat jumlah orang & pelanggaran,
tabel log, dan tombol unduh hasil video/CSV.

## Tahap 7 — Ekspor & Optimasi

```bash
python src/export_model.py --weights runs/detect/train/weights/best.pt --format onnx --benchmark
python src/export_model.py --weights best.pt --format engine   # TensorRT FP16 (butuh GPU NVIDIA)
python src/export_model.py --weights best.pt --format tflite   # INT8, untuk mobile/edge
```

| Target | Model | Catatan |
|---|---|---|
| Raspberry Pi 5 / Jetson Nano | yolov8n + INT8 TFLite/TensorRT | ekspektasi 3–10 FPS |
| Jetson Orin / PC edge GPU | yolov8s + TensorRT FP16 | 20–40 FPS |
| Server GPU | yolov8s / yolov8m | akurasi vs latensi bebas |

## Troubleshooting Umum

| Gejala | Penyebab umum | Solusi |
|---|---|---|
| `CUDA out of memory` | batch/imgsz terlalu besar | turunkan `--batch 8` / `--imgsz 512`, atau `--device cpu` |
| mAP rendah (&lt;0.7) | data kurang/label jelek/klas imbalance | tambah data per kelas (target 300–500+), cek label, `--fl-gamma 1.5 --oversample-min 100` |
| Objek kecil terlewat | resolusi inference terlalu rendah | naikkan `--imgsz 960` (train & predict), atau saat train set `mosaic` + `scale` lebih agresif |
| Banyak false positive `no_helmet` | helmet kecil/blur terdeteksi sebagai no_helmet | naikkan `--conf`, perbanyak data helmet dari sudut CCTV/jarak jauh |
| Webcam tidak terbuka | index salah / permission | coba `--source 1`, cek `ls /dev/video*`, beri izin kamera |
| FPS rendah di CPU | wajar untuk yolov8s/m | pakai yolov8n, ekspor ONNX, atau `--device 0` |
| Recall no_helmet rendah | kelas pelanggaran minoritas | oversampling, tambah foto orang tanpa helm dari berbagai sudut, turunkan conf threshold prediksi |
| RTSP putus-putus | bandwidth LAN | turunkan resolusi stream CCTV, atau gunakan `ffmpeg` re-encode dulu |

## Tabel Tuning (jika hasil kurang baik)

| Masalah | Langkah 1 | Langkah 2 | Langkah 3 |
|---|---|---|---|
| mAP@0.5 &lt; 0.85 | +data (300–500/kelas) | ganti yolov8n → yolov8s/m | imgsz 640 → 960 |
| Recall no_* rendah | oversample kelas langka | tambah gambar pelanggaran eksplisit | fl_gamma 1.5, turunkan conf ke 0.3 |
| Banyak false alarm | naikkan conf 0.4 → 0.5 | naikkan min_consecutive_frames ke 8–10 | perbaiki label FP di data |
| Objek kecil terlewat | imgsz 960 saat predict | train dengan scale augmentation lebih tinggi | pertimbangkan yolov8m/SAHI tiling |
| Latensi tinggi | yolov8n | ekspor ONNX/TensorRT | turunkan imgsz ke 416/512 |

## Testing

```bash
pytest tests/ -v
```

## Cam SCRCPY
scrcpy --no-audio --max-size=1024 --window-title=scrcpy-hp --keyboard=uhid --mouse=uhid