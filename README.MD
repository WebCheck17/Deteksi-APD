Berikut kode `README.md` yang dirancang dengan gaya halaman profil/landing page repositori GitHub modern (lengkap dengan *hero header* rata tengah, *badges* `shields.io`, *quick navigation*, ringkasan metrik visual, dan bagian *collapsible* `<details>`):

```markdown
<div align="center">

# 🦺 PPE Detection — Deteksi APD Berbasis YOLOv8

**Sistem Deteksi Multi-Kelas untuk Kepatuhan Masker, Helm, dan Rompi Keselamatan pada Sektor Konstruksi & Industri Berat**

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://www.python.org/)
[![YOLOv8](https://img.shields.io/badge/Ultralytics-YOLOv8m-00FFFF?style=for-the-badge&logo=yolo&logoColor=black)](https://github.com/ultralytics/ultralytics)
[![PyTorch](https://img.shields.io/badge/PyTorch-CUDA-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](https://pytorch.org/)
[![Dataset](https://img.shields.io/badge/Dataset-3.280_Images_|_7_Classes-2EA44F?style=for-the-badge)](#1-dataset--pembagian-anti-leakage)
[![Status](https://img.shields.io/badge/Stage-JATI_Paper_%2B_v3_Dev-FF6F00?style=for-the-badge)](#ringkasan-performa)

[Ringkasan Performa](#-ringkasan-performa) •
[Dataset](#-1-dataset--pembagian-anti-leakage) •
[Instalasi](#-2-instalasi) •
[Pelatihan & Evaluasi](#-3-pelatihan--evaluasi) •
[Inferensi](#-4-inferensi--demo) •
[Tim Penulis](#-tim-penulis)

</div>

---

## 📌 Gambaran Umum

Repositori ini berisi implementasi dan evaluasi deteksi objek **7 kelas** Alat Pelindung Diri (APD) dalam satu arsitektur **YOLOv8m** (`person`, `helmet`, `mask`, `vest`, `no_helmet`, `no_mask`, `no_vest`), mencakup:

1. **Protokol Naskah Utama (JATI):** Evaluasi 5-fold *cross-validation* dan *hold-out test set* dengan pembagian data *leak-free* berbasis kelompok foto, pembandingan deskriptif terhadap `YOLOv5u`, serta analisis kesalahan (*False Negative*).
2. **Pengembangan Lanjutan (`yolov8m_ppe_v3`):** Evaluasi *checkpoint* terbaik (`best.pt`), pengukuran kecepatan inferensi *real-time*, dan diagnostik kesalahan (`TP` / `FP` / `FN`) per kelas.

---

## 📊 Ringkasan Performa

| Tahap Evaluasi | Bobot / Protokol | Precision | Recall | F1-Score | mAP@0,5 | mAP@0,5:0,95 | Latensi |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Naskah Utama — Validasi** | 5-Fold CV (`last.pt`, 100 epoch) | 83,2 ± 1,5% | 75,8 ± 0,8% | 79,3 ± 1,1% | 81,0 ± 1,7% | 51,5 ± 1,9% | — |
| **Naskah Utama — Data Uji** | 477 citra tetap (`last.pt`) | 78,3 ± 1,4% | 69,5 ± 1,6% | 73,6 ± 0,6% | 75,1 ± 0,9% | 47,0 ± 0,5% | — |
| **Pengembangan (`ppe_v3`)** | Split Validasi 589 citra (`best.pt`) | **94,59%** | **89,83%** | **92,15%** | **93,61%** | **74,39%** | **20,4 ms/citra** |

> **Catatan Metodologis:** Naskah utama menggunakan rata-rata 5 lipatan dari bobot *epoch* terakhir (`conf=0,001`, NMS `IoU=0,7`), sedangkan iterasi `yolov8m_ppe_v3` mengevaluasi *checkpoint* `best.pt` pada split validasi `589` citra (`2.789` instans *ground truth*, `imgsz=640`, Tesla T4).

---

## 🗂️ Struktur Repositori

```text
.
├── .github/                 # Konfigurasi & workflow GitHub
├── app/                     # Aplikasi antarmuka demo deteksi APD
├── configs/                 # Konfigurasi dataset (data.yaml) & parameter
├── src/                     # Modul utama pipeline (pelatihan, evaluasi, utilitas)
├── models/                  # Direktori penyimpanan bobot lokal (bobot .pt dikecualikan)
├── requirements.txt         # Daftar dependensi Python
├── packages.txt             # Dependensi sistem (opsional untuk deployment)
└── README.md                # Dokumentasi utama proyek

```

---

## 🧩 1. Dataset & Pembagian Anti-Leakage

Dataset menggabungkan tiga sumber publik **Roboflow Universe** (`no vest detector`, `construction site safety moniter`, dan `helmet mask detection final`) dengan total **3.280 citra** dan **19.633 anotasi** pada **7 kelas**.

| ID | Kelas | Kategori | Jumlah Anotasi | Citra Memuat Kelas | AP@0,5 Uji (JATI) | AP@0,5 (`ppe_v3`) |
| --- | --- | --- | --- | --- | --- | --- |
| `0` | `person` | Subjek Pekerja | 6.471 | 2.744 | 90,0% | 97,9% |
| `1` | `helmet` | Kepatuhan APD | 2.798 | 1.606 | 80,3% | 95,4% |
| `2` | `mask` | Kepatuhan APD | 3.392 | 1.093 | 88,3% | 95,8% |
| `3` | `vest` | Kepatuhan APD | 1.821 | 1.431 | 77,7% | 97,2% |
| `4` | `no_helmet` | Pelanggaran | 3.490 | 1.062 | 80,6% | 95,4% |
| `5` | `no_mask` | Pelanggaran | 972 | 462 | 34,8% | 74,3% |
| `6` | `no_vest` | Pelanggaran | 689 | 289 | 73,7% | 99,2% |

* **Pelengkapan Anotasi `person`:** Karena dataset sumber tidak melabeli `person`, label dilengkapi otomatis menggunakan `YOLOv8m` pralatih COCO (`conf = 0,4`, NMS `IoU = 0,7`) lalu diaudit ulang (`6.471` kotak dipertahankan dari `7.344` deteksi awal).
* **Pembagian Tanpa Kebocoran (*Leak-Free*):** Citra dikelompokkan berdasarkan nama dasar sebelum penanda `.rf.` (`2.517` kelompok awal) dan digabung menggunakan *image hash* jarak `<= 3` menjadi **`2.175` kelompok unik**, lalu dipartisi menjadi **477 citra uji tetap** (`15%`) dan **2.803 citra** (`85%`) untuk **5-fold cross-validation** dengan irisan kelompok antar-subset bernilai nol.
* **Catatan Hitungan Citra:** Satu citra dapat memuat lebih dari satu kelas/objek secara bersamaan sehingga kolom *"Citra Memuat Kelas"* bersifat tumpang tindih dan tidak dijumlahkan langsung ke total `3.280` citra (`3.267` citra memiliki minimal 1 anotasi dan `13` citra merupakan latar kosong).

---

## ⚙️ 2. Instalasi

```bash
# 1. Clone repositori
git clone [https://github.com/WebCheck17/NAMA-REPO.git](https://github.com/WebCheck17/NAMA-REPO.git)
cd NAMA-REPO

# 2. Buat dan aktifkan virtual environment
python -m venv .venv
# Windows:
.venv\Scripts\activate
# Linux / macOS:
source .venv/bin/activate

# 3. Instal dependensi
pip install -r requirements.txt

# 4. Verifikasi dukungan GPU CUDA (opsional)
python -c "import torch; print('CUDA tersedia:', torch.cuda.is_available())"

```

---

## 🚀 3. Pelatihan & Evaluasi

### Konfigurasi Pelatihan Utama

* **Arsitektur:** `YOLOv8m` (bobot awal COCO), `imgsz=640`, `batch=16`, `epochs=100`, `seed=42`
* **Optimizer:** SGD (`lr0=0,01`, *linear decay* ke `0,01×`, `momentum=0,937`, `weight_decay=0,0005`, *warm-up* `3` epoch, AMP)
* **Lingkungan:** Google Colab GPU Tesla T4 (`Ultralytics 8.3.40`)

```bash
# Melatih model YOLOv8m
yolo detect train data=configs/data.yaml model=yolov8m.pt epochs=100 imgsz=640 batch=16 seed=42

# Mengevaluasi bobot terbaik pada data validasi/uji
yolo detect val data=configs/data.yaml model=runs/detect/train/weights/best.pt imgsz=640

```

---

## 🎥 4. Inferensi & Demo

```bash
# Prediksi pada folder gambar
yolo detect predict model=runs/detect/train/weights/best.pt source=path/to/images imgsz=640 conf=0.25 save=True

# Prediksi real-time melalui webcam
yolo detect predict model=runs/detect/train/weights/best.pt source=0 imgsz=640 conf=0.25 show=True

# Menjalankan aplikasi demo antarmuka web (sesuaikan nama file di folder app/)
streamlit run app/app.py

```

```bash
scrcpy --no-audio --max-size=1024 --window-title=scrcpy-hp --keyboard=uhid --mouse=uhid

```

---

## 🛠️ Troubleshooting Singkat

| Kendala | Penyebab Umum | Solusi |
| --- | --- | --- |
| `CUDA out of memory` | Ukuran `batch` atau `imgsz` melebihi kapasitas VRAM | Turunkan `batch=8` atau `imgsz=512`, atau jalankan di CPU |
| `no_mask` sering terlewat | Sampel `no_mask` relatif sedikit (`972` anotasi) & ukuran wajah kecil | Tambah variasi data `no_mask` dan turunkan ambang `conf` khusus kelas minoritas |
| FPS rendah saat demo | Inferensi berjalan di CPU tanpa akselerasi GPU | Gunakan `YOLOv8n`/`YOLOv8s` atau ekspor model ke format `ONNX` / `TensorRT` |

---

## 👥 Tim Penulis

**Program Studi Teknik Informatika — Universitas Bina Sarana Informatika, Jakarta**

* **Fadlan Bilali El Karim**
* **Finanda Maulana Ariva**
* **Muhammad Denis Perdana**
* **Rachmat Adi Purnama**
* **Sujiliani Heristian**
* **Veti Apriana**