import argparse
import os
import platform
import subprocess
from pathlib import Path

import cv2
from ultralytics import YOLO

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def gambar_deteksi(result, thickness=2):
    """Gambar box + label berisi nama kelas dan PERSENTASE kepercayaan, mis. 'person 92%'."""
    img = result.orig_img.copy()
    fs = max(0.5, img.shape[1] / 1100)
    th_txt = max(1, int(fs * 2))
    for box in result.boxes:
        k = int(box.cls)
        conf = float(box.conf)
        x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
        color = ((37 * k) % 255, (17 + 91 * k) % 255, (131 + 53 * k) % 255)
        label = f"{result.names[k]} {conf * 100:.0f}%"
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th_txt)
        y0 = max(y1 - th - 10, 0)
        cv2.rectangle(img, (x1, y0), (x1 + tw + 8, y0 + th + 10), color, -1)
        cv2.putText(img, label, (x1 + 4, y0 + th + 3), cv2.FONT_HERSHEY_SIMPLEX, fs, (0, 0, 0), th_txt)
    return img


def buka_file(path):
    """Buka file gambar otomatis pakai aplikasi default (Windows/Mac/Linux)."""
    try:
        if platform.system() == "Windows":
            os.startfile(path)
        elif platform.system() == "Darwin":
            subprocess.run(["open", path])
        else:
            subprocess.run(["xdg-open", path])
    except Exception:
        print(f"  (tidak bisa membuka otomatis, buka manual: {path})")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="path gambar atau folder")
    p.add_argument("--model", default="yolo11n.pt",
                    help="yolo11n.pt (cepat) / yolo11s.pt / yolo11m.pt (lebih akurat, lebih lambat)")
    p.add_argument("--conf", type=float, default=0.25, help="ambang confidence, makin kecil makin sensitif")
    p.add_argument("--iou", type=float, default=0.5, help="ambang NMS; naikkan (mis. 0.7) jika banyak objek berdempetan hilang")
    p.add_argument("--imgsz", type=int, default=1280, help="resolusi input; naikkan untuk objek kecil (HP, tas)")
    p.add_argument("--out", default="hasil", help="folder output")
    p.add_argument("--no-open", action="store_true", help="jangan buka hasil otomatis")
    a = p.parse_args()

    model = YOLO(a.model)
    out = Path(a.out)
    out.mkdir(exist_ok=True)

    src = Path(a.source)
    files = sorted(f for f in src.iterdir() if f.suffix.lower() in EXT) if src.is_dir() else [src]
    if not files:
        raise SystemExit(f"Tidak ada gambar ditemukan di '{a.source}'.")

    hasil_paths = []
    for f in files:
        r = model.predict(str(f), conf=a.conf, iou=a.iou, imgsz=a.imgsz, verbose=False)[0]
        out_path = out / f"{f.stem}_deteksi.jpg"
        cv2.imwrite(str(out_path), gambar_deteksi(r))
        hasil_paths.append(out_path)

        counts = {}
        print(f"\n{f.name}:")
        for box in r.boxes:
            name = r.names[int(box.cls)]
            counts[name] = counts.get(name, 0) + 1
        if counts:
            for name, jml in counts.items():
                confs = [float(b.conf) * 100 for b in r.boxes if r.names[int(b.cls)] == name]
                print(f"  - {name}: {jml} (confidence {min(confs):.0f}-{max(confs):.0f}%)")
        else:
            print("  - tidak ada objek terdeteksi")

    print(f"\nSelesai. {len(files)} gambar diproses, hasil ada di folder: {out}/")
    if not a.no_open:
        print("Membuka hasil...")
        for p_img in hasil_paths:
            buka_file(str(p_img))


if __name__ == "__main__":
    main()
