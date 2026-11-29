"""
detect_table.py — Deteksi Meja Kosong vs Terisi untuk Restoran 🍽️

Definisi:
    TERISI = ada PERSON di zona kursi/duduk sekitar meja (jumlah orang ditampilkan).
    KOSONG = tidak ada PERSON di zona kursi/duduk sekitar meja.
    Barang di atas meja (gelas, piring, dll.) TIDAK dihitung.

Cara kerja:
    1. YOLO pretrained (COCO) mendeteksi 'dining table' (kelas 60) dan 'person' (kelas 0)
    2. Area meja diperluas ke zona kursi di sekelilingnya
    3. Tiap person di-assign ke SATU meja saja (yang terdekat) agar tidak terhitung ganda
       di meja yang berdekatan
    4. Meja TERISI -> overlay MERAH, meja KOSONG -> overlay HIJAU,
       person yang duduk di meja diberi bounding box BIRU

Cara pakai:
    python detect_table.py --source sample_restoran/restoran_1.jpg
    python detect_table.py --source sample_restoran/
    python detect_table.py --source sample_restoran/ --conf 0.15 --model yolo11s.pt
"""

import argparse
import os
import platform
import subprocess
from pathlib import Path

import cv2
import numpy as np
from ultralytics import YOLO

EXT = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

PERSON_CLS = 0   # 'person'
TABLE_CLS = 60   # 'dining table'

HIJAU = (0, 200, 0)      # BGR
MERAH = (0, 0, 220)
BIRU = (255, 120, 0)
PUTIH = (255, 255, 255)


# ─── Geometri ────────────────────────────────────────────────────────────────

def hitung_overlap(box_a, box_b):
    """Luas irisan / luas box_a."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    if x1 >= x2 or y1 >= y2:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    if area_a == 0:
        return 0.0
    return (x2 - x1) * (y2 - y1) / area_a


def jarak_pusat(box_a, box_b):
    """Jarak euclidean antar pusat dua box."""
    cx_a, cy_a = (box_a[0] + box_a[2]) / 2, (box_a[1] + box_a[3]) / 2
    cx_b, cy_b = (box_b[0] + box_b[2]) / 2, (box_b[1] + box_b[3]) / 2
    return ((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2) ** 0.5


def perluas_ke_zona_kursi(box, img_shape, faktor_samping=0.6, faktor_atas=0.8, faktor_bawah=0.3):
    """Perluas box meja ke zona kursi (lebih lebar ke samping & atas, sesuai perspektif kamera)."""
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    h_img, w_img = img_shape[:2]
    return (
        max(0, int(x1 - w * faktor_samping)),
        max(0, int(y1 - h * faktor_atas)),
        min(w_img, int(x2 + w * faktor_samping)),
        min(h_img, int(y2 + h * faktor_bawah)),
    )


def person_di_zona_meja(person_box, zona, min_overlap=0.05):
    """True jika person overlap dengan zona, atau titik tengah / titik kaki-nya ada di dalam zona."""
    if hitung_overlap(person_box, zona) > min_overlap:
        return True
    cx = (person_box[0] + person_box[2]) / 2
    cy_bawah = person_box[3]
    cy_tengah = (person_box[1] + person_box[3]) / 2
    if zona[0] <= cx <= zona[2] and (zona[1] <= cy_bawah <= zona[3] or zona[1] <= cy_tengah <= zona[3]):
        return True
    return False


# ─── Analisis ────────────────────────────────────────────────────────────────

def ekstrak_deteksi(result):
    """Pisahkan hasil YOLO menjadi list meja [(box, conf)] dan list person [box]."""
    meja, person = [], []
    for b in result.boxes:
        cls_id = int(b.cls)
        xyxy = tuple(map(int, b.xyxy[0].tolist()))
        if cls_id == TABLE_CLS:
            meja.append((xyxy, float(b.conf)))
        elif cls_id == PERSON_CLS:
            person.append(xyxy)
    return meja, person


def analisis_meja(meja_dets, person_boxes, img_shape):
    """Tentukan status tiap meja dari keberadaan person di zona kursinya.

    Setiap person hanya di-assign ke 1 meja (yang terdekat dari zona yang memuatnya),
    supaya zona yang saling tumpang tindih tidak menghitung orang yang sama dua kali.

    Returns:
        list of dict: box, zona_kursi, status, jumlah_orang, orang_boxes, conf
    """
    hasil = []
    for box_meja, conf in meja_dets:
        hasil.append({
            'box': box_meja,
            'zona_kursi': perluas_ke_zona_kursi(box_meja, img_shape),
            'status': 'KOSONG',
            'jumlah_orang': 0,
            'orang_boxes': [],
            'conf': conf,
        })

    for pb in person_boxes:
        kandidat = [m for m in hasil if person_di_zona_meja(pb, m['zona_kursi'])]
        if not kandidat:
            continue
        # jarak dinormalisasi diagonal meja, supaya meja besar & kecil adil
        def skor(m):
            diag = max(1.0, ((m['box'][2] - m['box'][0]) ** 2 + (m['box'][3] - m['box'][1]) ** 2) ** 0.5)
            return jarak_pusat(pb, m['box']) / diag
        terbaik = min(kandidat, key=skor)
        terbaik['orang_boxes'].append(pb)

    for m in hasil:
        m['jumlah_orang'] = len(m['orang_boxes'])
        m['status'] = 'TERISI' if m['jumlah_orang'] > 0 else 'KOSONG'
    return hasil


# ─── Visualisasi ─────────────────────────────────────────────────────────────

def gambar_overlay_meja(img, daftar_meja, alpha=0.35):
    """Overlay HIJAU (kosong) / MERAH (terisi) pada meja, bbox BIRU pada person, plus label."""
    fs = max(0.6, img.shape[1] / 1200)
    th = max(2, int(fs * 2.5))

    # 1) fill transparan dulu, supaya border & label di atasnya tetap tajam
    overlay = img.copy()
    for m in daftar_meja:
        warna = HIJAU if m['status'] == 'KOSONG' else MERAH
        x1, y1, x2, y2 = m['box']
        cv2.rectangle(overlay, (x1, y1), (x2, y2), warna, -1)
    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)

    # 2) border meja, bbox person, label
    for m in daftar_meja:
        x1, y1, x2, y2 = m['box']
        kosong = m['status'] == 'KOSONG'
        warna = HIJAU if kosong else MERAH
        cv2.rectangle(img, (x1, y1), (x2, y2), warna, 3)

        for (px1, py1, px2, py2) in m['orang_boxes']:
            cv2.rectangle(img, (px1, py1), (px2, py2), BIRU, 2)
            cv2.putText(img, "person", (px1, max(15, py1 - 5)),
                        cv2.FONT_HERSHEY_SIMPLEX, fs * 0.5, BIRU, max(1, th - 1))

        # NB: cv2.putText tidak bisa render emoji/unicode, jadi pakai teks biasa
        label = "KOSONG | Tersedia" if kosong else f"TERISI | {m['jumlah_orang']} orang"
        (tw, th_txt), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        atas = y1 - th_txt - 16
        if atas < 0:            # meja mepet atas gambar -> label di dalam meja
            atas = y1 + 2
        cv2.rectangle(img, (x1, atas), (x1 + tw + 16, atas + th_txt + 14), warna, -1)
        cv2.putText(img, label, (x1 + 8, atas + th_txt + 4),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, PUTIH, th)

        cv2.putText(img, f"conf: {m['conf'] * 100:.0f}%", (x1 + 5, max(15, y2 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.6, PUTIH, max(1, th - 1))
    return img


def gambar_ringkasan(img, daftar_meja):
    """Panel ringkasan di pojok kiri atas."""
    total = len(daftar_meja)
    kosong = sum(1 for m in daftar_meja if m['status'] == 'KOSONG')
    terisi = total - kosong
    orang = sum(m['jumlah_orang'] for m in daftar_meja)

    lines = [
        ("STATUS MEJA RESTORAN", PUTIH),
        (f"Total meja         : {total}", PUTIH),
        (f"Meja KOSONG        : {kosong}", (0, 255, 0)),
        (f"Meja TERISI        : {terisi}", (0, 0, 255)),
        (f"Total orang di meja: {orang}", BIRU),
    ]

    fs = max(0.5, img.shape[1] / 1600)
    th = max(1, int(fs * 2))
    padding = 10

    max_w, line_h = 0, 0
    for text, _ in lines:
        (tw, th_line), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        max_w, line_h = max(max_w, tw), max(line_h, th_line)

    panel_h = min(img.shape[0], len(lines) * (line_h + 12) + 2 * padding)
    panel_w = min(img.shape[1], max_w + 2 * padding + 10)

    sub = img[0:panel_h, 0:panel_w].copy()
    cv2.addWeighted(np.zeros_like(sub), 0.6, sub, 0.4, 0, sub)
    img[0:panel_h, 0:panel_w] = sub

    for i, (text, warna) in enumerate(lines):
        y = 30 + i * (line_h + 12)
        cv2.putText(img, text, (padding, y), cv2.FONT_HERSHEY_SIMPLEX, fs, warna, th)
    return img


# ─── Pipeline ────────────────────────────────────────────────────────────────

def proses_gambar(path, model, conf, out_dir):
    """Deteksi -> analisis meja -> overlay -> simpan."""
    # classes=[0, 60]: hanya person & dining table
    result = model.predict(str(path), conf=conf, iou=0.5, imgsz=1280,
                           classes=[PERSON_CLS, TABLE_CLS], verbose=False)[0]

    img = result.orig_img.copy()
    meja_dets, person_boxes = ekstrak_deteksi(result)
    daftar_meja = analisis_meja(meja_dets, person_boxes, img.shape)

    if daftar_meja:
        img = gambar_overlay_meja(img, daftar_meja)
        img = gambar_ringkasan(img, daftar_meja)

        total = len(daftar_meja)
        kosong = sum(1 for m in daftar_meja if m['status'] == 'KOSONG')
        print(f"\n{'=' * 50}")
        print(f"📸 {Path(path).name}")
        print(f"   🪑 Total meja  : {total}")
        print(f"   🟢 Meja KOSONG : {kosong}")
        print(f"   🔴 Meja TERISI : {total - kosong}")
        for i, m in enumerate(daftar_meja, 1):
            icon = "🟢" if m['status'] == 'KOSONG' else "🔴"
            print(f"      Meja {i}: {icon} {m['status']} ({m['jumlah_orang']} orang)")
    else:
        cv2.putText(img, "Tidak ada meja terdeteksi", (30, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.0, MERAH, 2)
        print(f"\n📸 {Path(path).name}: tidak ada meja terdeteksi")
        print("   💡 Tips: turunkan --conf (mis. 0.15) atau pakai model lebih besar (yolo11s.pt)")

    out_path = out_dir / f"{Path(path).stem}_meja.jpg"
    cv2.imwrite(str(out_path), img)
    return out_path


def buka_file(path):
    """Buka gambar dengan aplikasi default OS."""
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
    p = argparse.ArgumentParser(
        description="🍽️ Deteksi Meja Kosong/Terisi untuk Restoran",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("--source", required=True, help="path gambar atau folder berisi gambar restoran")
    p.add_argument("--model", default="yolo11n.pt",
                   help="model YOLO (default: yolo11n.pt; yolo11s.pt/yolo11m.pt lebih akurat)")
    p.add_argument("--conf", type=float, default=0.20,
                   help="ambang confidence (default: 0.20)")
    p.add_argument("--out", default="hasil_meja", help="folder output (default: hasil_meja/)")
    p.add_argument("--no-open", action="store_true", help="jangan buka hasil otomatis")
    args = p.parse_args()

    print("🍽️  Deteksi Meja Restoran — Kosong vs Terisi")
    print("=" * 50)

    model = YOLO(args.model)
    out_dir = Path(args.out)
    out_dir.mkdir(exist_ok=True)

    src = Path(args.source)
    if src.is_dir():
        files = sorted(f for f in src.iterdir() if f.suffix.lower() in EXT)
    elif src.is_file() and src.suffix.lower() in EXT:
        files = [src]
    else:
        raise SystemExit(f"❌ Tidak ada gambar ditemukan di '{args.source}'.")
    if not files:
        raise SystemExit(f"❌ Tidak ada gambar ditemukan di '{args.source}'.")

    print(f"📂 Memproses {len(files)} gambar dari '{args.source}'")
    print(f"🤖 Model: {args.model} | Confidence: {args.conf}")

    hasil_paths = [proses_gambar(f, model, args.conf, out_dir) for f in files]

    print(f"\n{'=' * 50}")
    print(f"✅ Selesai! {len(files)} gambar diproses.")
    print(f"📁 Hasil disimpan di: {out_dir}/")

    if not args.no_open:
        print("🖼️  Membuka hasil...")
        for p_img in hasil_paths:
            buka_file(str(p_img))


if __name__ == "__main__":
    main()