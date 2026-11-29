# Panduan Project Object Detection (Deep Learning)

Tujuan: sistem yang bisa mendeteksi objek (orang, meja, kursi, dll.) pada **foto, video, dan webcam**.
Metode: **YOLO11 (Ultralytics)** dengan *transfer learning*. Model pretrained di dataset **COCO (80 kelas)** sudah bisa mendeteksi `person`, `chair`, `dining table`, `laptop`, `bottle`, dst.

---

## Tahap 0 — Pahami konsep (untuk laporan & tanya jawab)

- **Object detection** = klasifikasi + lokalisasi (bounding box + label + confidence).
- **YOLO (You Only Look Once)** = detektor *one-stage*: satu kali forward pass memprediksi box & kelas sekaligus, sehingga cepat (real-time).
- **Transfer learning** = memakai bobot yang sudah dilatih di COCO, lalu *fine-tune* ke dataset sendiri, jadi butuh data & waktu lebih sedikit.
- **NMS (Non-Max Suppression)** = membuang box yang saling tumpang tindih untuk objek yang sama.
- **IoU** = luas irisan / luas gabungan dua box. Dipakai untuk menentukan prediksi benar.
- **Metrik**: Precision, Recall, **mAP@0.5**, **mAP@0.5:0.95**, FPS (kecepatan).

## Tahap 1 — Setup (10 menit)

Butuh Python 3.9+.

```bash
python -m venv venv
venv\Scripts\activate          # Windows   (Mac/Linux: source venv/bin/activate)
pip install -r requirements.txt
```

Tanpa GPU tidak masalah untuk *inference*. Untuk *training*, pakai Google Colab (gratis, Runtime > Change runtime type > **T4 GPU**).

## Tahap 2 — Jalankan deteksi dengan model pretrained (langsung jadi)

```bash
# Foto (satu file atau satu folder)
python detect_image.py --source foto.jpg

# Video (disimpan ke output.mp4)
python detect_video.py --source video.mp4 --save

# Webcam real-time (tekan q untuk keluar)
python detect_video.py --source 0 --show
```

Bobot `yolo11n.pt` otomatis terunduh saat pertama dijalankan. Model lain: `yolo11s.pt` (lebih akurat, lebih lambat), `yolo11m.pt`, dst.

### 🍽️ Deteksi Meja Restoran (Kosong vs Terisi)

Fitur khusus untuk konteks bisnis restoran — mendeteksi meja yang **KOSONG** (overlay hijau) dan **TERISI** (overlay merah).

```bash
# Satu gambar restoran
python detect_table.py --source sample_restoran/restoran_1.jpg

# Semua gambar dalam folder
python detect_table.py --source sample_restoran/

# Lebih sensitif (turunkan confidence)
python detect_table.py --source sample_restoran/ --conf 0.15

# Tanpa buka otomatis
python detect_table.py --source sample_restoran/ --no-open
```

**Cara kerja:** YOLO mendeteksi `dining table` dan `person` dari model COCO pretrained. Jika ada orang di dekat/atas meja → meja **TERISI** (merah). Jika tidak → meja **KOSONG** (hijau). Juga mempertimbangkan objek di atas meja (gelas, piring, botol, dll.) sebagai indikator tambahan.

**Hasil:** disimpan di folder `hasil_meja/` dengan overlay warna dan panel ringkasan.

Fitur ini juga tersedia di aplikasi web (Streamlit), pilih mode **"🍽️ Deteksi Meja Restoran"**.

## Tahap 3 — Aplikasi web (nilai plus untuk demo)

```bash
streamlit run app.py
```

Fitur: upload gambar, upload video, ambil foto dari kamera, slider confidence, dan hitung jumlah objek.

## Tahap 4 — (Opsional tapi disarankan) Fine-tuning dataset sendiri

Dosen biasanya menilai lebih tinggi kalau ada proses *training*, bukan hanya memakai model jadi.

1. **Kumpulkan data**: minimal 100–300 foto per kelas (foto sendiri di kelas/kos/kampus, atau dari Roboflow Universe: https://universe.roboflow.com).
2. **Anotasi**: pakai Roboflow (gratis, web) atau LabelImg. Gambar kotak di tiap objek + beri label.
3. **Export** format **YOLOv11 / YOLOv8** (sudah ada split train/val/test + `data.yaml`).
4. Bagi data: 70% train, 20% val, 10% test. Tambah *augmentation* (flip, brightness) di Roboflow.
5. **Training** (di Colab):

```python
!pip install ultralytics
# upload / download dataset ke Colab, lalu:
!python train.py --data data.yaml --epochs 50 --batch 16
```

   Atau langsung: `!yolo detect train data=data.yaml model=yolo11n.pt epochs=50 imgsz=640`

6. Hasil ada di `runs/train/`: `weights/best.pt`, `results.png` (kurva loss & mAP), `confusion_matrix.png`, `val_batch*_pred.jpg`.
7. Pakai model hasil training:

```bash
python detect_image.py --source foto.jpg --model runs/train/weights/best.pt
```

Di aplikasi web, isi kolom "Bobot model" dengan `runs/train/weights/best.pt`.

## Tahap 5 — Evaluasi (bahan bab hasil & pembahasan)

Isi tabel seperti ini dari output `train.py`:

| Model | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 | FPS |
|---|---|---|---|---|---|
| YOLO11n pretrained (COCO) | | | | | |
| YOLO11n fine-tuned | | | | | |

Bandingkan minimal 2 model (misal `yolo11n` vs `yolo11s`) untuk pembahasan speed vs akurasi. FPS terlihat di output `detect_video.py`.

Analisis yang bisa ditulis: kelas mana yang paling sering salah (lihat confusion matrix), pengaruh pencahayaan/oklusi, objek kecil sulit dideteksi, pengaruh threshold confidence.

## Tahap 6 — Struktur laporan

1. Pendahuluan (latar belakang, tujuan, batasan)
2. Landasan teori (CNN, object detection, YOLO, metrik)
3. Metodologi (dataset, arsitektur, hyperparameter, alur sistem)
4. Implementasi (setup, kode, aplikasi)
5. Hasil & pembahasan (tabel metrik, gambar deteksi, kegagalan model)
6. Kesimpulan & saran
7. Daftar pustaka (YOLO: Redmon et al., 2016; Ultralytics docs; COCO: Lin et al., 2014)

## Tahap 7 — Pembagian tugas kelompok (contoh 4 orang)

- **A**: setup & inference gambar/video, uji berbagai kondisi
- **B**: kumpul data + anotasi Roboflow
- **C**: training di Colab + evaluasi metrik
- **D**: aplikasi web + slide presentasi
- Semua: menulis bagian laporan masing-masing

## Tahap 8 — Tips presentasi & antisipasi pertanyaan dosen

- Demo live (webcam) + siapkan video cadangan kalau kamera/internet bermasalah.
- Siap jawab: Kenapa YOLO, bukan Faster R-CNN? (kecepatan real-time). Apa itu mAP? Apa fungsi NMS? Apa bedanya pretrained vs fine-tuned? Kenapa confidence diatur 0.4? Apa yang dilakukan kalau overfitting? (augmentation, data lebih banyak, early stopping).
- Tunjukkan juga contoh **kegagalan** model dan analisisnya. Ini menunjukkan kalian paham, bukan sekadar menjalankan.

## Troubleshooting

- `cv2.imshow` error di Colab: jangan pakai `--show`, pakai `--save`.
- Webcam tidak terbuka: coba `--source 1`.
- Training lambat di laptop: pakai Colab GPU, kecilkan `--imgsz 480` atau `--batch 8`.
- Out of memory: turunkan `--batch`.
