"""Aplikasi web deteksi objek (Streamlit).

Jalankan:  streamlit run app.py

Fitur:
  - Upload gambar (deteksi objek umum)
  - Upload video (deteksi objek umum)
  - Kamera (foto)
  - 🍽️ Deteksi Meja Restoran (meja kosong vs terisi)
"""
import tempfile
from collections import Counter

import cv2
import numpy as np
import streamlit as st
from ultralytics import YOLO

st.set_page_config(page_title="Object Detection", page_icon="🔍", layout="wide")
st.title("🔍 Deteksi Objek dengan YOLO")


@st.cache_resource
def load_model(path):
    return YOLO(path)


# ═══════════════════════════════════════════════════════════════════════════════
# Fungsi-fungsi untuk Deteksi Meja Restoran
# ═══════════════════════════════════════════════════════════════════════════════
PERSON_CLS = 0
TABLE_CLS = 60
TABLE_ITEM_CLS = {39, 40, 41, 42, 43, 44, 45, 46, 47, 48, 49, 50, 51, 52,
                  53, 54, 55, 62, 63, 64, 65, 67, 73}


def _hitung_overlap(box_a, box_b):
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    if x1 >= x2 or y1 >= y2:
        return 0.0
    intersection = (x2 - x1) * (y2 - y1)
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    return intersection / area_a if area_a else 0.0


def _perluas_box(box, faktor=0.3):
    x1, y1, x2, y2 = box
    w, h = x2 - x1, y2 - y1
    return (x1 - w * faktor, y1 - h * faktor, x2 + w * faktor, y2 + h * faktor)


def analisis_meja(result, overlap_threshold=0.05, proximity_ratio=1.5):
    """Analisis setiap meja: kosong atau terisi."""
    meja_list, person_boxes, item_boxes = [], [], []

    for box in result.boxes:
        cls_id = int(box.cls)
        xyxy = tuple(map(int, box.xyxy[0].tolist()))
        conf_val = float(box.conf)
        if cls_id == TABLE_CLS:
            meja_list.append({'box': xyxy, 'conf': conf_val})
        elif cls_id == PERSON_CLS:
            person_boxes.append(xyxy)
        elif cls_id in TABLE_ITEM_CLS:
            item_boxes.append(xyxy)

    hasil = []
    for meja in meja_list:
        bm = meja['box']
        bm_luas = _perluas_box(bm)
        diag = ((bm[2] - bm[0]) ** 2 + (bm[3] - bm[1]) ** 2) ** 0.5

        jumlah_orang = 0
        for pb in person_boxes:
            overlap = _hitung_overlap(pb, bm_luas)
            cx_a, cy_a = (pb[0] + pb[2]) / 2, (pb[1] + pb[3]) / 2
            cx_b, cy_b = (bm[0] + bm[2]) / 2, (bm[1] + bm[3]) / 2
            dist = ((cx_a - cx_b) ** 2 + (cy_a - cy_b) ** 2) ** 0.5
            if overlap > overlap_threshold or dist < diag * proximity_ratio:
                jumlah_orang += 1

        jumlah_item = sum(1 for ib in item_boxes if _hitung_overlap(ib, bm_luas) > overlap_threshold)
        terisi = jumlah_orang > 0 or jumlah_item >= 3

        hasil.append({
            'box': bm,
            'status': 'TERISI' if terisi else 'KOSONG',
            'jumlah_orang': jumlah_orang,
            'jumlah_item': jumlah_item,
            'conf': meja['conf'],
        })
    return hasil


def gambar_meja_restoran(img, daftar_meja, alpha=0.35):
    """Render overlay hijau (kosong) / merah (terisi) pada gambar."""
    overlay = img.copy()
    fs = max(0.6, img.shape[1] / 1200)
    th = max(2, int(fs * 2.5))

    for meja in daftar_meja:
        x1, y1, x2, y2 = meja['box']
        if meja['status'] == 'KOSONG':
            color = (0, 200, 0)
            label = f"KOSONG | Tersedia"
        else:
            color = (0, 0, 220)
            label = f"TERISI | {meja['jumlah_orang']} orang"

        cv2.rectangle(overlay, (x1, y1), (x2, y2), color, -1)
        cv2.rectangle(img, (x1, y1), (x2, y2), color, 3)

        (tw, th_txt), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, fs, th)
        label_y = max(y1 - 5, th_txt + 10)
        cv2.rectangle(img, (x1, label_y - th_txt - 10), (x1 + tw + 16, label_y + 5), color, -1)
        cv2.putText(img, label, (x1 + 8, label_y - 3),
                    cv2.FONT_HERSHEY_SIMPLEX, fs, (255, 255, 255), th)

        conf_label = f"conf: {meja['conf']*100:.0f}%"
        cv2.putText(img, conf_label, (x1 + 5, y2 - 8),
                    cv2.FONT_HERSHEY_SIMPLEX, fs * 0.6, (255, 255, 255), max(1, th - 1))

    cv2.addWeighted(overlay, alpha, img, 1 - alpha, 0, img)
    return img


# ═══════════════════════════════════════════════════════════════════════════════
# Sidebar
# ═══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("Pengaturan")
    weights = st.text_input("Bobot model", "yolo11n.pt")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.40, 0.05)
    mode = st.radio("Sumber input", [
        "Upload gambar",
        "Upload video",
        "Kamera (foto)",
        "🍽️ Deteksi Meja Restoran",
    ])

model = load_model(weights)


# ═══════════════════════════════════════════════════════════════════════════════
# Fungsi tampilan umum
# ═══════════════════════════════════════════════════════════════════════════════
def show_counts(result):
    counts = Counter(result.names[int(c)] for c in result.boxes.cls.tolist())
    if counts:
        st.write("**Objek terdeteksi:**", ", ".join(f"{k} ({v})" for k, v in counts.items()))
    else:
        st.write("Tidak ada objek terdeteksi.")


def detect_bytes(data: bytes):
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    r = model.predict(img, conf=conf, verbose=False)[0]
    col1, col2 = st.columns(2)
    col1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB), caption="Asli", use_container_width=True)
    col2.image(cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB), caption="Hasil deteksi", use_container_width=True)
    show_counts(r)


# ═══════════════════════════════════════════════════════════════════════════════
# Mode utama
# ═══════════════════════════════════════════════════════════════════════════════
if mode == "Upload gambar":
    f = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "webp"])
    if f:
        detect_bytes(f.read())

elif mode == "Kamera (foto)":
    f = st.camera_input("Ambil foto")
    if f:
        detect_bytes(f.getvalue())

elif mode == "🍽️ Deteksi Meja Restoran":
    st.subheader("🍽️ Deteksi Meja Kosong/Terisi — Konteks Restoran")
    st.markdown("""
    **Cara kerja:**
    - 🟢 **HIJAU** = meja **KOSONG** → siap digunakan tamu baru
    - 🔴 **MERAH** = meja **TERISI** → sedang dipakai

    Upload foto restoran untuk menganalisis status meja.
    """)

    conf_meja = st.slider("Confidence (meja)", 0.05, 0.95, 0.20, 0.05,
                          help="Turunkan jika meja tidak terdeteksi")

    uploaded = st.file_uploader("Upload gambar restoran", type=["jpg", "jpeg", "png", "webp"],
                                accept_multiple_files=True)
    if uploaded:
        for file in uploaded:
            img_bytes = file.read()
            img = cv2.imdecode(np.frombuffer(img_bytes, np.uint8), cv2.IMREAD_COLOR)
            r = model.predict(img, conf=conf_meja, iou=0.5, imgsz=1280, verbose=False)[0]

            daftar_meja = analisis_meja(r)

            col1, col2 = st.columns(2)
            col1.image(cv2.cvtColor(img, cv2.COLOR_BGR2RGB),
                       caption="Gambar Asli", use_container_width=True)

            if daftar_meja:
                img_result = gambar_meja_restoran(img.copy(), daftar_meja)
                col2.image(cv2.cvtColor(img_result, cv2.COLOR_BGR2RGB),
                           caption="Hasil Analisis Meja", use_container_width=True)

                # Statistik
                total = len(daftar_meja)
                kosong = sum(1 for m in daftar_meja if m['status'] == 'KOSONG')
                terisi = total - kosong

                st.markdown("---")
                c1, c2, c3 = st.columns(3)
                c1.metric("🪑 Total Meja", total)
                c2.metric("🟢 Meja Kosong", kosong)
                c3.metric("🔴 Meja Terisi", terisi)

                # Detail per meja
                for i, m in enumerate(daftar_meja, 1):
                    icon = "🟢" if m['status'] == 'KOSONG' else "🔴"
                    st.write(f"{icon} **Meja {i}**: {m['status']} "
                             f"({m['jumlah_orang']} orang, {m['jumlah_item']} item, "
                             f"conf: {m['conf']*100:.0f}%)")
            else:
                col2.warning("Tidak ada meja terdeteksi. Coba turunkan confidence threshold.")

            st.markdown("---")

else:  # Upload video
    f = st.file_uploader("Pilih video", type=["mp4", "avi", "mov", "mkv"])
    if f:
        tmp = tempfile.NamedTemporaryFile(delete=False, suffix=".mp4")
        tmp.write(f.read())
        tmp.close()
        cap = cv2.VideoCapture(tmp.name)
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
        holder, info, bar = st.empty(), st.empty(), st.progress(0)
        i = 0
        while cap.isOpened():
            ok, frame = cap.read()
            if not ok:
                break
            r = model.predict(frame, conf=conf, verbose=False)[0]
            holder.image(cv2.cvtColor(r.plot(), cv2.COLOR_BGR2RGB), use_container_width=True)
            counts = Counter(r.names[int(c)] for c in r.boxes.cls.tolist())
            info.write(f"Frame {i + 1}/{total}: " + (", ".join(f"{k} ({v})" for k, v in counts.items()) or "-"))
            i += 1
            bar.progress(min(i / total, 1.0))
        cap.release()
        st.success("Selesai memproses video.")
