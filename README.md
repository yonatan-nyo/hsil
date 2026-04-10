# AI Surgical Tracking MVP

Sistem pelacak bedah berbasis kamera laptop menggunakan ArUco marker dan OpenCV.

---

## 🧪 Cara Menggunakan Prototype

Bagian ini menjelaskan **objek fisik apa yang perlu disiapkan** dan **bagaimana posisinya di depan kamera** agar sistem dapat bekerja.

---

### 🛒 Bahan yang Dibutuhkan

| Bahan | Simulasi Untuk | Spesifikasi |
|-------|---------------|-------------|
| **Kotak kecil** (kardus/kayu) | Tulang / target operasi | Ukuran minimal 8×8 cm, permukaan datar |
| **Pena tebal / spidol besar** | Alat bor / drill | Pena berdiameter ≥ 1 cm, pegangan nyaman |
| **Marker ID 1** (hasil cetak) | Sensor posisi tulang | Ditempel rata di permukaan atas kotak |
| **Marker ID 2** (hasil cetak) | Sensor posisi bor | Ditempel di ujung / sisi pena |
| **Selotip bening** | - | Untuk menempelkan marker agar tidak bergeser |
| **Meja dengan pencahayaan cukup** | - | Hindari cahaya dari belakang (backlit) |

---

### 📐 Cara Menempel Marker di Objek

#### Marker ID 1 → Kotak (Simulasi Tulang)
```
┌─────────────────────────┐
│                         │  ← Permukaan atas kotak
│   ┌─────────────────┐   │
│   │  [MARKER ID 1]  │   │  ← Tempel marker di tengah,
│   │   (BONE TARGET) │   │     rata dan tidak miring
│   └─────────────────┘   │
└─────────────────────────┘
```
- Tempel di **permukaan paling atas** kotak dengan posisi **mendatar**
- Pastikan seluruh sisi putih di sekitar marker **tidak tertutup**
- Marker harus **tidak terlipat/melengkung**

#### Marker ID 2 → Pena (Simulasi Alat Bor)
```
     ╔═══════════╗
     ║ [MARKER 2]║  ← Tempel di bagian badan pena,
     ║  (DRILL)  ║     dekat ujung (±3 cm dari tip)
     ╚═══════════╝
    ───────────────────── ← Pena / spidol
                    ◄── ujung "bor"
```
- Tempel di **sisi badan pena yang flat** (atau bungkus melingkar — masih bisa terdeteksi)
- Idealnya di **sisi yang menghadap kamera** saat dipegang

---

### 🎥 Posisi di Depan Kamera

```
        [ LAPTOP CAMERA ]
               │
               │  jarak ideal: 30–60 cm
               │
        ───────┼─────────────────────────────
        │      │                            │
        │    [KOTAK]          [PENA]        │ ← meja
        │   Marker ID 1    Marker ID 2      │
        ────────────────────────────────────
```

**Aturan framing:**
- Kedua objek harus **terlihat sekaligus** dalam satu frame kamera
- Jarak kamera ke objek: **30–60 cm** (terlalu dekat → marker terpotong, terlalu jauh → tidak terdeteksi)
- Pencahayaan: **lampu dari samping/depan**, bukan dari belakang
- Hindari bayangan jatuh di atas marker

---

### 🎬 Skenario Demo Langkah per Langkah

#### Persiapan (lakukan sekali)
1. Cetak `marker_id1_bone_target.png` dan `marker_id2_drill_tool.png`
2. Tempel Marker ID 1 di permukaan atas kotak kardus
3. Tempel Marker ID 2 di badan pena (dekat ujung)
4. Letakkan kotak di atas meja menghadap kamera
5. Ukur sisi hitam marker yang tercetak → update `MARKER_SIZE_CM` di `track_markers.py`

#### Saat Demo Berlangsung
```
Langkah 1: Jalankan aplikasi
    $ python surgical_app.py

Langkah 2: Klik "▶ START TRACKING"
    → Kamera mulai mendeteksi kedua marker

Langkah 3: Pegang pena (Marker ID 2) seperti memegang alat bor
    → Arahkan pena tegak lurus ke permukaan atas kotak (Marker ID 1)
    → STATUS: ON TARGET + garis HIJAU = posisi sudah benar

Langkah 4: Miringkan pena secara perlahan > 5°
    → STATUS: DEVIATION + garis MERAH = sistem mendeteksi deviasi

Langkah 5: Tutup salah satu marker dengan tangan
    → "TRACKING LOST — STOP" muncul = failsafe aktif

Langkah 6: Set Target Depth di slider (misal: 3.0 cm)
    → Gerakkan pena mendekati kotak → lihat nilai "REMAINING" turun
```

#### ✅ Demo Dianggap Berhasil Jika:
- Garis AR (hijau/merah) muncul antara kedua marker
- Nilai **DISTANCE** berubah saat pena digerakkan mendekati/menjauhi kotak
- Nilai **DEVIATION** berubah saat pena dimiringkan
- **TRACKING LOST** muncul saat salah satu marker ditutup

---

## 📁 Struktur File

```
surgical_tracking/
├── requirements.txt        # Dependensi Python
├── generate_aruco.py       # [Fase 1] Generate marker ArUco yang bisa dicetak
├── calibrate_camera.py     # [Fase 1] Kalibrasi kamera laptop
├── track_markers.py        # [Fase 2 & 3] Engine tracking + overlay AR
├── surgical_app.py         # [Fase 4] Aplikasi GUI utama (Tkinter)
├── calibration_data.npz    # [Auto-generated] Hasil kalibrasi kamera
├── aruco_markers/          # [Auto-generated] File PNG marker untuk dicetak
├── calibration_images/     # [Auto-generated] Foto untuk kalibrasi
└── screenshots/            # [Auto-generated] Screenshot sesi tracking
```

---

## ⚙️ Setup Awal

### 1. Buat Virtual Environment

```bash
cd surgical_tracking
python3 -m venv venv
source venv/bin/activate          # macOS/Linux
# atau: venv\Scripts\activate     # Windows
pip install -r requirements.txt
```

---

## 🚀 Urutan Eksekusi (Ikuti Fase 1 → 4)

### Fase 1A: Generate Marker ArUco

```bash
python generate_aruco.py
```

- Output: `aruco_markers/marker_id1_bone_target.png` dan `marker_id2_drill_tool.png`
- **Cetak** kedua file PNG tersebut di ukuran asli (100%)
- **Ukur** sisi hitam kotak marker yang tercetak dalam sentimeter
- Update nilai `MARKER_SIZE_CM` di **`track_markers.py`** sesuai hasil ukuran

---

### Fase 1B: Kalibrasi Kamera (Sangat Direkomendasikan)

1. Cetak papan catur dari: https://docs.opencv.org/4.x/pattern.png  
   (9×6 inner corners, pastikan **tidak** diubah ukurannya)
2. Ukur panjang satu kotak papan catur → set `SQUARE_SIZE_CM` di kalibrasi
3. Jalankan:

```bash
python calibrate_camera.py
```

4. Gerakkan papan catur ke berbagai sudut dan jarak
5. Tunggu hingga 15+ frame terdeteksi otomatis
6. Tekan **Q** untuk menyimpan → file `calibration_data.npz` dibuat
7. Cek reprojection error: **< 1px = Excellent**, < 2px = Good

> **Jika melewati kalibrasi**: Sistem akan menggunakan estimasi default. Pengukuran mungkin kurang akurat namun tracking tetap berfungsi.

---

### Fase 2 & 3: Test Tracking (Standalone)

```bash
python track_markers.py
```

Tampilkan kamera dengan overlay AR langsung. Tempel:
- **Marker ID 1** (BONE TARGET) → ke objek target (kotak/tulang simulasi)
- **Marker ID 2** (DRILL TOOL) → ke ujung alat bor/pena

---

### Fase 4: Jalankan Aplikasi Utama

```bash
python surgical_app.py
```

---

## 🖥️ Panduan GUI

| Elemen | Fungsi |
|--------|--------|
| **▶ START TRACKING** | Aktifkan kamera dan mulai deteksi marker |
| **⏹ STOP TRACKING** | Hentikan tracking (kamera tetap berjalan) |
| **Target Depth slider** | Set kedalaman target bor (0.5–15 cm) |
| **📸 Screenshot** | Simpan frame saat ini ke folder `screenshots/` |
| **STATUS: ON TARGET** | Deviasi sudut < 5° → aman |
| **STATUS: DEVIATION** | Deviasi sudut > 5° → peringatan merah |
| **STATUS: LOST ⚠** | Marker tidak terdeteksi → HENTIKAN operasi |

---

## 🎯 Interpretasi Overlay AR

```
BONE [sumbu XYZ merah/hijau/biru]
  │
  │ ── ── ──  (garis putus-putus)
  │                 ← Lintasan ideal menuju target depth
  ▼
DRILL [titik bulat]
```

- **Garis HIJAU** = sudut deviasi ≤ 5° → alat sejajar target
- **Garis MERAH** = sudut deviasi > 5° → koreksi arah alat
- **"TRACKING LOST — STOP"** = salah satu/dua marker hilang dari kamera

---

## 🔧 Konfigurasi Parameter

Edit konstanta di atas `track_markers.py`:

| Variabel | Default | Keterangan |
|----------|---------|------------|
| `MARKER_SIZE_CM` | `5.0` | **Wajib diupdate** setelah mencetak marker |
| `BONE_MARKER_ID` | `1` | ID ArUco untuk target tulang |
| `DRILL_MARKER_ID` | `2` | ID ArUco untuk alat bor |
| `TARGET_DEPTH_CM` | `3.0` | Kedalaman target default |
| `DEVIATION_THRESHOLD_DEG` | `5.0` | Batas sudut sebelum alert merah |

---

## 🛠️ Troubleshooting

| Masalah | Solusi |
|---------|--------|
| Marker tidak terdeteksi | Pastikan pencahayaan cukup, marker tidak buram/terlipat |
| Jarak/sudut tidak akurat | Jalankan kalibrasi kamera terlebih dahulu |
| FPS rendah (< 10) | Kurangi resolusi di `track_markers.py` ke 640×480 |
| Kamera tidak terbuka | Coba `camera_index=1` jika laptop punya dua kamera |
| `ModuleNotFoundError` | Pastikan virtual environment aktif dan `pip install -r requirements.txt` sudah dijalankan |
| `DA-v2 loading...` badge di layar | Normal — model Depth Anything v2 sedang warm-up (~30 detik pertama) |
| `DA-v2 OFF` badge | `torch`/`transformers` belum terinstall — jalankan `pip install -r requirements.txt` |

---

## 🧠 Depth Anything v2 — Hybrid Distance Mode

Sistem ini menggunakan dua sumber data yang saling melengkapi:

```
ArUco Marker
  ├── Orientasi (rvec)     → Sudut deviasi drill   [akurat, 30 FPS]
  └── Posisi absolut (tvec) → Skala referensi jarak [dipakai sebagai anchor]

Depth Anything v2 (Google/HuggingFace)
  ├── Depth map per-pixel   → Jarak tiap titik di frame
  └── Di-scale dg anchor ArUco → Jarak drill ke tulang lebih akurat
```

**Cara kerjanya:**
1. ArUco memberikan posisi absolut tulang (Z cm) sebagai **titik acuan skala**
2. Depth Anything v2 membuat depth map seluruh frame di background thread
3. Sistem menyample kedalaman di titik pusat pixel masing-masing marker
4. Jarak akhir dihitung ulang menggunakan Z yang sudah terkalibrasi

**Apa yang terlihat di layar:**
- Badge **`DA-v2 X.X cm`** (hijau) → depth-fused distance aktif
- Badge **`DA-v2 loading...`** (biru) → model sedang warm-up
- Badge **`DA-v2 OFF`** (abu-abu) → fallback ke ArUco-only

> Model yang digunakan: `depth-anything/Depth-Anything-V2-Small-hf`  
> Berjalan di Apple MPS (M1/M2) / CUDA / CPU otomatis — **100% gratis, offline setelah download pertama**

---

## 📋 Dependensi

```
opencv-python>=4.8.0
opencv-contrib-python>=4.8.0   # Wajib untuk modul ArUco
numpy>=1.24.0
Pillow>=10.0.0                 # Untuk tampilan Tkinter
torch>=2.0.0                   # Depth Anything v2
torchvision>=0.15.0
transformers>=4.38.0           # HuggingFace model hub
```

---

*MVP ini dibuat sebagai proof-of-concept. Tidak untuk penggunaan klinis.*
