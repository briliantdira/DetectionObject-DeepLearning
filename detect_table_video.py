"""
detect_table_video.py — Deteksi Meja Kosong vs Terisi untuk Restoran (VERSI VIDEO) 🍽️

Versi video dari detect_table.py. Logika deteksi & tampilan overlay SAMA:
    TERISI = ada PERSON di zona kursi sekitar meja  -> overlay MERAH
    KOSONG = tidak ada PERSON di zona kursi          -> overlay HIJAU
    Person yang duduk di meja diberi bbox BIRU, panel ringkasan di pojok kiri atas.

Tambahan khusus video (supaya hasil tidak berkedip antar frame):
    1. Meja dilacak antar frame (IoU matching) -> posisi box dihaluskan (EMA)
    2. Meja baru baru ditampilkan setelah terlihat beberapa frame berturut-turut
    3. Status berubah TERISI -> KOSONG hanya jika tidak ada orang selama --jeda detik
       (orang berdiri sebentar / tertutup / gagal terdeteksi tidak langsung bikin meja "kosong")

Cara pakai (file detect_table.py harus ada di folder yang sama):
    python detect_table_video.py --source video/restoran.mp4 --save
    python detect_table_video.py --source video/restoran.mp4 --save --show
    python detect_table_video.py --source 0 --show                    # webcam
    python detect_table_video.py --source rtsp://user:pass@ip/stream --show   # CCTV IP
    python detect_table_video.py --source video.mp4 --save --skip 3 --conf 0.15 --model yolo11s.pt
"""

import argparse
import time
from pathlib import Path

import cv2
from ultralytics import YOLO

# Pakai ulang fungsi dari versi gambar -> hasil visual identik
from detect_table import (
    PERSON_CLS,
    TABLE_CLS,
    analisis_meja,
    ekstrak_deteksi,
    gambar_overlay_meja,
    gambar_ringkasan,
)


# ─── Pelacak meja antar frame ────────────────────────────────────────────────

def iou(a, b):
    x1, y1 = max(a[0], b[0]), max(a[1], b[1])
    x2, y2 = min(a[2], b[2]), min(a[3], b[3])
    if x1 >= x2 or y1 >= y2:
        return 0.0
    inter = (x2 - x1) * (y2 - y1)
    union = ((a[2] - a[0]) * (a[3] - a[1])) + ((b[2] - b[0]) * (b[3] - b[1])) - inter
    return inter / union if union > 0 else 0.0


class PelacakMeja:
    """Menjaga identitas & status meja stabil dari frame ke frame."""

    def __init__(self, frame_jeda, iou_min=0.3, max_hilang=60, min_hits=3, alpha_box=0.35):
        self.frame_jeda = max(1, int(frame_jeda))  # berapa frame tanpa orang -> KOSONG
        self.iou_min = iou_min
        self.max_hilang = max_hilang               # frame meja boleh "hilang" sebelum dibuang
        self.min_hits = min_hits                   # frame minimal sebelum meja ditampilkan
        self.alpha_box = alpha_box
        self.tracks = []

    def update(self, daftar_meja):
        """daftar_meja: output analisis_meja() dari frame ini."""
        # 1) cocokkan deteksi baru dengan track lama (greedy, IoU terbesar dulu)
        pasangan = []
        for ti, t in enumerate(self.tracks):
            for di, d in enumerate(daftar_meja):
                v = iou(t['box'], d['box'])
                if v >= self.iou_min:
                    pasangan.append((v, ti, di))
        pasangan.sort(reverse=True)

        pakai_t, pakai_d = set(), set()
        for _, ti, di in pasangan:
            if ti in pakai_t or di in pakai_d:
                continue
            pakai_t.add(ti)
            pakai_d.add(di)
            self._perbarui(self.tracks[ti], daftar_meja[di])

        # 2) track yang tidak cocok -> hilang +1 (status dipertahankan)
        for ti, t in enumerate(self.tracks):
            if ti not in pakai_t:
                t['hilang'] += 1
                t['orang_boxes'] = []

        # 3) deteksi yang tidak cocok -> track baru
        for di, d in enumerate(daftar_meja):
            if di not in pakai_d:
                ada_orang = d['jumlah_orang'] > 0
                self.tracks.append({
                    'box': tuple(float(v) for v in d['box']),
                    'conf': d['conf'],
                    'hits': 1,
                    'hilang': 0,
                    'sepi': 0 if ada_orang else self.frame_jeda + 1,
                    'jumlah_tahan': d['jumlah_orang'],   # jumlah orang terakhir yang terlihat
                    'orang_boxes': d['orang_boxes'],
                    'status': 'TERISI' if ada_orang else 'KOSONG',
                })

        # 4) buang track yang terlalu lama hilang
        self.tracks = [t for t in self.tracks if t['hilang'] <= self.max_hilang]

    def _perbarui(self, t, d):
        a = self.alpha_box
        t['box'] = tuple((1 - a) * o + a * n for o, n in zip(t['box'], d['box']))
        t['conf'] = (1 - a) * t['conf'] + a * d['conf']
        t['hits'] += 1
        t['hilang'] = 0
        t['orang_boxes'] = d['orang_boxes']
        if d['jumlah_orang'] > 0:
            t['jumlah_tahan'] = d['jumlah_orang']
            t['sepi'] = 0
            t['status'] = 'TERISI'
        else:
            t['sepi'] += 1
            if t['sepi'] > self.frame_jeda:
                t['status'] = 'KOSONG'

    def tampil(self, shape):
        """Track yang sudah terkonfirmasi, dalam format yang dipakai fungsi overlay."""
        h, w = shape[:2]
        keluar = []
        for t in self.tracks:
            if t['hits'] < self.min_hits:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in t['box'])
            keluar.append({
                'box': (max(0, x1), max(0, y1), min(w, x2), min(h, y2)),
                'status': t['status'],
                # selama masa jeda, tetap tampilkan jumlah orang terakhir (bukan "0 orang")
                'jumlah_orang': t['jumlah_tahan'] if t['status'] == 'TERISI' else 0,
                'orang_boxes': t['orang_boxes'],
                'conf': t['conf'],
            })
        return keluar


# ─── Utilitas ────────────────────────────────────────────────────────────────

def gambar_info_video(img, fps, frame_idx, total_frame, fps_video):
    """FPS proses + waktu video di pojok kanan atas."""
    detik = frame_idx / fps_video if fps_video else 0
    teks = f"FPS: {fps:.1f} | {int(detik // 60):02d}:{int(detik % 60):02d}"
    if total_frame > 0:
        teks += f" | frame {frame_idx}/{total_frame}"
    fs = max(0.5, img.shape[1] / 1800)
    (tw, th), _ = cv2.getTextSize(teks, cv2.FONT_HERSHEY_SIMPLEX, fs, 2)
    x = img.shape[1] - tw - 20
    cv2.rectangle(img, (x - 8, 8), (img.shape[1] - 8, th + 24), (0, 0, 0), -1)
    cv2.putText(img, teks, (x, th + 14), cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), 2)
    return img


def main():
    p = argparse.ArgumentParser(
        description="🍽️ Deteksi Meja Kosong/Terisi untuk Restoran — versi VIDEO",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--source", required=True,
                   help="path video, 0 untuk webcam, atau URL RTSP kamera CCTV")
    p.add_argument("--model", default="yolo11n.pt",
                   help="model YOLO (default: yolo11n.pt; yolo11s.pt/yolo11m.pt lebih akurat)")
    p.add_argument("--conf", type=float, default=0.20, help="ambang confidence (default: 0.20)")
    p.add_argument("--imgsz", type=int, default=960,
                   help="ukuran input model (default: 960; naikkan ke 1280 untuk akurasi, turunkan untuk kecepatan)")
    p.add_argument("--skip", type=int, default=1,
                   help="deteksi tiap N frame, frame lain memakai hasil pelacakan (default: 1 = semua frame)")
    p.add_argument("--jeda", type=float, default=3.0,
                   help="detik tanpa orang sebelum status berubah ke KOSONG (default: 3.0)")
    p.add_argument("--save", action="store_true", help="simpan hasil ke folder hasil_video/")
    p.add_argument("--show", action="store_true", help="tampilkan jendela (tekan q untuk keluar)")
    p.add_argument("--out", default=None, help="nama file output (default: hasil_video/<nama>_meja.mp4)")
    a = p.parse_args()

    if not a.save and not a.show:
        print("ℹ️  Tidak ada --save / --show, hasil hanya dihitung. Tambahkan salah satunya.")

    sumber_webcam = a.source.isdigit()
    cap = cv2.VideoCapture(int(a.source) if sumber_webcam else a.source)
    if not cap.isOpened():
        raise SystemExit(f"❌ Gagal membuka sumber video: {a.source}")

    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps_video = cap.get(cv2.CAP_PROP_FPS) or 30
    total_frame = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if not sumber_webcam else 0
    if total_frame < 0:  # stream RTSP kadang melaporkan nilai negatif
        total_frame = 0

    writer = None
    if a.save:
        if a.out is None:
            out_dir = Path("hasil_video")
            out_dir.mkdir(exist_ok=True)
            stem = "webcam" if sumber_webcam else Path(a.source).stem
            a.out = str(out_dir / f"{stem}_meja.mp4")
        else:
            Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        writer = cv2.VideoWriter(a.out, cv2.VideoWriter_fourcc(*"mp4v"), fps_video, (w, h))

    print("🍽️  Deteksi Meja Restoran (VIDEO) — Kosong vs Terisi")
    print("=" * 50)
    print(f"🎞️  Sumber: {a.source} | {w}x{h} @ {fps_video:.0f} fps"
          + (f" | {total_frame} frame" if total_frame else ""))
    print(f"🤖 Model: {a.model} | conf: {a.conf} | imgsz: {a.imgsz} | skip: {a.skip} | jeda: {a.jeda}s")

    model = YOLO(a.model)
    pelacak = PelacakMeja(frame_jeda=a.jeda * fps_video / max(1, a.skip))

    n, t0 = 0, time.time()
    max_kosong, max_terisi = 0, 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if n % max(1, a.skip) == 0:
                r = model.predict(frame, conf=a.conf, iou=0.5, imgsz=a.imgsz,
                                  classes=[PERSON_CLS, TABLE_CLS], verbose=False)[0]
                meja_dets, person_boxes = ekstrak_deteksi(r)
                pelacak.update(analisis_meja(meja_dets, person_boxes, frame.shape))

            daftar_meja = pelacak.tampil(frame.shape)
            out = frame.copy()
            if daftar_meja:
                out = gambar_overlay_meja(out, daftar_meja)
                out = gambar_ringkasan(out, daftar_meja)
                kosong = sum(1 for m in daftar_meja if m['status'] == 'KOSONG')
                max_kosong = max(max_kosong, kosong)
                max_terisi = max(max_terisi, len(daftar_meja) - kosong)
            else:
                cv2.putText(out, "Tidak ada meja terdeteksi", (30, 50),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 220), 2)

            n += 1
            fps = n / max(1e-6, time.time() - t0)
            out = gambar_info_video(out, fps, n, total_frame, fps_video)

            if writer:
                writer.write(out)
            if a.show:
                cv2.imshow("Deteksi Meja Restoran (q = keluar)", out)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if total_frame and n % 50 == 0:
                print(f"   ... {n}/{total_frame} frame ({n / total_frame * 100:.0f}%) | {fps:.1f} FPS")
    except KeyboardInterrupt:
        print("\n⏹️  Dihentikan oleh pengguna.")
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()

    print(f"\n{'=' * 50}")
    print(f"✅ Selesai! {n} frame diproses | rata-rata {n / max(1e-6, time.time() - t0):.1f} FPS")
    if daftar_meja:
        kosong = sum(1 for m in daftar_meja if m['status'] == 'KOSONG')
        print(f"   Kondisi akhir: 🟢 {kosong} KOSONG | 🔴 {len(daftar_meja) - kosong} TERISI")
    if writer:
        print(f"📁 Video hasil disimpan: {a.out}")


if __name__ == "__main__":
    main()
