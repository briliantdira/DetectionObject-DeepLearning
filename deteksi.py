"""
deteksi.py — Deteksi objek dari GAMBAR, VIDEO, atau WEBCAM pakai YOLO.
Hasil langsung ditampilkan di jendela (tidak disimpan ke folder), jadi tidak akan pernah dobel.

Cara pakai:
    python deteksi.py --source gambar/foto.jpg     -> satu gambar
    python deteksi.py --source gambar               -> semua gambar dalam folder
    python deteksi.py --source video/video1.mp4     -> video
    python deteksi.py --source 0                     -> webcam real-time

Gambar : tekan tombol apa saja untuk lanjut ke gambar berikutnya.
Video/webcam : tekan 'q' untuk berhenti.
"""
import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

EKSTENSI_GAMBAR = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def gambar_kotak(hasil):
    """Gambar kotak + label 'nama_objek 92%' (nama kelas + persentase kepercayaan)."""
    img = hasil.orig_img.copy()
    for box in hasil.boxes:
        nama = hasil.names[int(box.cls)]
        persen = float(box.conf) * 100
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        label = f"{nama} {persen:.0f}%"
        cv2.rectangle(img, (x1, y1), (x2, y2), (0, 255, 0), 2)
        cv2.putText(img, label, (x1, max(y1 - 8, 15)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return img


def deteksi_satu_gambar(path, model, conf):
    hasil = model.predict(path, conf=conf, verbose=False)[0]
    jumlah = {}
    for box in hasil.boxes:
        nama = hasil.names[int(box.cls)]
        jumlah[nama] = jumlah.get(nama, 0) + 1
    print(f"{Path(path).name}: {jumlah or 'tidak ada objek terdeteksi'}")

    cv2.imshow(f"{Path(path).name} - tekan tombol apa saja untuk lanjut", gambar_kotak(hasil))
    cv2.waitKey(0)
    cv2.destroyAllWindows()


def deteksi_video_atau_webcam(sumber, model, conf):
    cap = cv2.VideoCapture(0 if sumber == "0" else sumber)
    if not cap.isOpened():
        raise SystemExit("Sumber video/webcam tidak bisa dibuka.")

    jumlah_frame, t_mulai = 0, time.time()
    while True:
        berhasil, frame = cap.read()
        if not berhasil:
            break

        hasil = model.predict(frame, conf=conf, verbose=False)[0]
        tampilan = gambar_kotak(hasil)

        jumlah_frame += 1
        fps = jumlah_frame / (time.time() - t_mulai)
        cv2.putText(tampilan, f"FPS: {fps:.1f}", (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        cv2.imshow("Deteksi Objek - tekan 'q' untuk keluar", tampilan)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="path gambar / folder gambar / video, atau 0 untuk webcam")
    parser.add_argument("--model", default="yolo11n.pt", help="bobot model YOLO")
    parser.add_argument("--conf", type=float, default=0.3, help="ambang confidence (0.1 - 0.9)")
    args = parser.parse_args()

    model = YOLO(args.model)
    sumber = args.source

    if sumber == "0" or sumber.isdigit():                       # webcam
        deteksi_video_atau_webcam(sumber, model, args.conf)
    elif Path(sumber).is_dir():                                   # folder berisi banyak gambar
        for f in sorted(Path(sumber).iterdir()):
            if f.suffix.lower() in EKSTENSI_GAMBAR:
                deteksi_satu_gambar(str(f), model, args.conf)
    elif Path(sumber).suffix.lower() in EKSTENSI_GAMBAR:          # satu gambar
        deteksi_satu_gambar(sumber, model, args.conf)
    else:                                                          # video
        deteksi_video_atau_webcam(sumber, model, args.conf)


if __name__ == "__main__":
    main()
