import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True, help="path video (mis. video/nama.mp4), atau 0 untuk webcam")
    p.add_argument("--model", default="yolo11n.pt")
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--save", action="store_true", help="simpan hasil ke folder hasil_video/")
    p.add_argument("--show", action="store_true", help="tampilkan jendela (tidak bisa di Colab)")
    p.add_argument("--out", default=None, help="nama file output (default: otomatis dari nama video sumber)")
    a = p.parse_args()

    if a.save and a.out is None:
        out_dir = Path("hasil_video")
        out_dir.mkdir(exist_ok=True)
        stem = Path(a.source).stem if not a.source.isdigit() else "webcam"
        a.out = str(out_dir / f"{stem}_deteksi.mp4")

    src = int(a.source) if a.source.isdigit() else a.source
    cap = cv2.VideoCapture(src)
    if not cap.isOpened():
        raise SystemExit("Gagal membuka sumber video/kamera.")

    model = YOLO(a.model)
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_in = cap.get(cv2.CAP_PROP_FPS) or 30
    writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_in, (w, h)) if a.save else None

    n, t0 = 0, time.time()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        r = model.predict(frame, conf=a.conf, verbose=False)[0]
        annotated = r.plot()
        n += 1
        fps = n / (time.time() - t0)
        cv2.putText(annotated, f"FPS: {fps:.1f}", (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)

        if writer:
            writer.write(annotated)
        if a.show:
            cv2.imshow("Object Detection (q = keluar)", annotated)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cap.release()
    if writer:
        writer.release()
        print(f"Video hasil disimpan: {a.out}")
    cv2.destroyAllWindows()
    print(f"Rata-rata FPS: {n / (time.time() - t0):.1f}")

if __name__ == "__main__":
    main()