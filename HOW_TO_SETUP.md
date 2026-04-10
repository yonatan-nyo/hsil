# HOW TO SETUP — AI Surgical Tracker

> Ikuti langkah ini **sekali** sebelum pertama kali menjalankan aplikasi.

---

## Langkah 1 — Instalasi Python & Tkinter

Pastikan Python 3.11–3.13 terinstall (3.14 butuh langkah ekstra untuk Tkinter):

```bash
brew install python@3.12          # jika belum ada
brew install python-tk@3.12       # wajib untuk Tkinter di macOS
```

> Jika sudah terlanjur pakai Python 3.14:
> ```bash
> brew install python-tk@3.14
> ```

---

## Langkah 2 — Virtual Environment & Dependencies

```bash
cd /path/ke/surgical_tracking

python3 -m venv venv
source venv/bin/activate          # macOS/Linux

pip install -r requirements.txt
```

---

## Langkah 3 — Generate & Cetak Marker ArUco

```bash
python tools/generate_aruco.py
```

File PNG akan terbuka otomatis dan tersimpan di `data/aruco_markers/`. **Cetak tiga file ini** di ukuran **100% (actual size)**, jangan "fit to page".

| File | Tempelkan Pada |
|------|---------------|
| `marker_id1_bone_target.png` | Permukaan atas kotak/kardus target |
| `marker_id2_drill_left.png`  | Sisi Kiri "bendera" karton pada bor |
| `marker_id3_drill_right.png` | Sisi Kanan (sebaliknya) pada karton yang sama |

### 📐 Aturan Pemasangan Fisik (SANGAT PENTING)

Berdasarkan algoritma `compute_angle_deg` di kode pelacakan, sistem menghitung sudut deviasi dengan **membandingkan Sumbu-Z** (garis tegak lurus yang keluar dari permukaan marker) dari kedua marker. Agar status menjadi **ON TARGET (0°)**, kedua marker harus **sejajar/paralel**.

1. **JANGAN DILIPAT / DITEKUK:** ArUco wajib ditempel pada permukaan yang 100% rata (datar). Jangan dililitkan ke badan pena/spidol yang silindris karena tidak akan terbaca. Tempel di atas karton/kardus kecil pipih, lalu tempelkan karton itu ke bor/pena.
2. **"Putar-putar" (Rotasi) TIDAK MASALAH:** Orientasi "atas-bawah" hasil print *(landscape/portrait/terbalik)* **tidak mengubah arah sumbu-Z**. Kamu bisa memutar-mutar marker seperti jarum jam saat menempelkannya, nilainya akan tetap stabil selama permukaannya tidak miring (pitch/yaw berubah).
3. **Bone Marker (ID 1):** Letakkan rata pada target operasi (misal permukaan kotak/meja), menghadap ke atas ke arah kamera.
4. **Drill Marker (Kiri ID 2 & Kanan ID 3):** 
   - Tempelkan pada sebuah karton kecil (seperti sayap/bendera) yang dilem di alat bor. 
   - Tempel Marker 2 di sisi KIRI karton, dan Marker 3 di sisi KANAN, sehingga saling membelakangi (back-to-back).
   - Pastikan ujung "Atas" marker *(titik di seberang tulisan ID)* selalu konsisten mengarah ke arah tusukan bor.
   - Sistem sekarang akan secara otomatis membaca bor dari sudut kamera manapun (kiri atau kanan) secara mulus!

> *Tip: Kamera akan kesulitan melacak jika kemiringan marker ke kamera lebih dari 60 derajat. Usahakan kamera memandang agak dari atas (sudut 45 derajat).*

---

## Langkah 4 — ✏️ NILAI YANG HARUS KAMU ISI

Setelah marker dicetak, **ukur sisi hitam marker di kertas** (dalam cm).

Buka file [`core/tracker.py`](core/tracker.py) dan ubah baris ini:

```python
# Baris ~31
MARKER_SIZE_CM = 5.0   # ← GANTI dengan ukuran aktual hasil cetakmu (cm)
```

Contoh: jika sisi hitam marker terukur **4.3 cm**, isi `4.3`.

> Nilai ini menentukan akurasi semua pengukuran jarak & sudut.
> Salah mengisi = semua angka yang tampil tidak akurat.

---

## Langkah 5 — (Opsional) Kalibrasi Kamera

> Lewati langkah ini jika hanya ingin demo cepat.
> Tanpa kalibrasi, sistem tetap berjalan tapi kurang akurat.

**Persiapan:**
1. Cetak papan catur dari: https://docs.opencv.org/4.x/pattern.png
2. Ukur satu kotak papan catur dalam cm

Buka [`tools/calibrate_camera.py`](tools/calibrate_camera.py) dan isi nilai ini:

```python
# Baris ~26
SQUARE_SIZE_CM = 2.5   # ← GANTI dengan ukuran satu kotak papan catur (cm)
```

Jalankan kalibrasi:

```bash
python tools/calibrate_camera.py
```

Gerakkan papan catur ke berbagai sudut → tunggu 15+ frame → tekan **Q**.
File `calibration_data.npz` akan tersimpan otomatis di root folder.

---

## Langkah 6 — Izin Kamera (macOS)

Buka: **System Settings → Privacy & Security → Camera**  
→ Aktifkan toggle untuk **Terminal** (atau IDE yang kamu pakai)

Ini hanya perlu dilakukan **sekali**.

---

## Langkah 7 — Jalankan Aplikasi

```bash
source venv/bin/activate
python main.py
```

---

## Ringkasan Nilai yang Perlu Diisi

| File | Variabel | Yang Harus Diisi |
|------|----------|-----------------|
| `core/tracker.py` | `MARKER_SIZE_CM` | ⚠️ **Wajib** — ukur marker setelah dicetak (cm) |
| `tools/calibrate_camera.py` | `SQUARE_SIZE_CM` | Opsional — ukur kotak papan catur (cm) |

---

*Setelah setup selesai, lihat [README.md](README.md) untuk panduan penggunaan lengkap.*
