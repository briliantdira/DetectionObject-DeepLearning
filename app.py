"""Aplikasi web deteksi objek (Streamlit).

Jalankan:  streamlit run app.py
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


with st.sidebar:
    st.header("Pengaturan")
    weights = st.text_input("Bobot model", "yolo11n.pt")
    conf = st.slider("Confidence threshold", 0.05, 0.95, 0.40, 0.05)
    mode = st.radio("Sumber input", ["Upload gambar", "Upload video", "Kamera (foto)"])

model = load_model(weights)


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


if mode == "Upload gambar":
    f = st.file_uploader("Pilih gambar", type=["jpg", "jpeg", "png", "webp"])
    if f:
        detect_bytes(f.read())

elif mode == "Kamera (foto)":
    f = st.camera_input("Ambil foto")
    if f:
        detect_bytes(f.getvalue())

else:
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
