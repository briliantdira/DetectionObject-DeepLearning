import argparse
import time

import cv2
from ultralytics import YOLO


def posisi_objek(cx, frame_w):
    """Tentukan LEFT / CENTER / RIGHT berdasarkan titik tengah box (cx) dibagi lebar frame."""
    if cx < frame_w / 3:
        return "LEFT"
    elif cx < 2 * frame_w / 3:
        return "CENTER"
    else:
        return "RIGHT"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", default="0", help="0 = webcam utama, 1 = webcam lain, atau path video")
    p.add_argument("--model", default="yolo11n.pt", help="bobot pretrained atau hasil training (best.pt)")
    p.add_argument("--conf", type=float, default=0.4, help="ambang confidence (0.1 - 0.9)")
    p.add_argument("--save", default=None, help="opsional: path untuk simpan rekaman, mis. hasil.mp4")
    a = p.parse_args()

    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit(f"Gagal membuka sumber '{a.source}'. Coba --source 1 jika webcam utama tidak terdeteksi.")

    model = YOLO(a.model)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or 640
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or 480
    writer = None
    if a.save:
        fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
        writer = cv2.VideoWriter(a.save, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h))

    # garis pembatas zona kiri/tengah/kanan, untuk ditampilkan di layar
    x1_line, x2_line = w // 3, 2 * w // 3

    n, t0 = 0, time.time()
    print("Kamera aktif. Tekan 'q' pada jendela video untuk keluar.\n")

    while True:
        ok, frame = cap.read()
        if not ok:
            print("Tidak bisa membaca frame dari kamera.")
            break

        r = model.predict(frame, conf=a.conf, verbose=False)[0]

        # garis panduan zona (opsional, boleh dihapus kalau tidak mau tampil)
        cv2.line(frame, (x1_line, 0), (x1_line, h), (80, 80, 80), 1)
        cv2.line(frame, (x2_line, 0), (x2_line, h), (80, 80, 80), 1)

        for box in r.boxes:
            cls_id = int(box.cls)
            conf_pct = float(box.conf) * 100
            name = r.names[cls_id]
            x1, y1, x2, y2 = map(int, box.xyxy[0].tolist())
            cx = (x1 + x2) // 2
            pos = posisi_objek(cx, w)

            color = (0, 255, 0) if pos == "CENTER" else (0, 165, 255) if pos == "LEFT" else (255, 0, 0)
            label = f"{name} {conf_pct:.0f}% | {pos}"

            cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
            (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
            cv2.rectangle(frame, (x1, max(y1 - th - 10, 0)), (x1 + tw + 6, y1), color, -1)
            cv2.putText(frame, label, (x1 + 3, max(y1 - 6, 10)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)

        n += 1
        fps = n / (time.time() - t0)
        cv2.putText(frame, f"FPS: {fps:.1f}  |  Objek: {len(r.boxes)}", (10, 25),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

        if writer:
            writer.write(frame)
        cv2.imshow("Deteksi Objek Real-time (tekan q untuk keluar)", frame)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break

    cap.release()
    if writer:
        writer.release()
        print(f"Rekaman disimpan: {a.save}")
    cv2.destroyAllWindows()
    print(f"Selesai. Rata-rata FPS: {n / (time.time() - t0):.1f}")


if __name__ == "__main__":
    main()
