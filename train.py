"""Fine-tuning YOLO pada dataset custom + evaluasi.

Contoh:
    python train.py --data data.yaml --epochs 50
Hasil (grafik, confusion matrix, bobot best.pt) ada di runs/train/
"""
import argparse

from ultralytics import YOLO


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--data", default="data.yaml")
    p.add_argument("--model", default="yolo11n.pt", help="bobot awal (transfer learning)")
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    a = p.parse_args()

    model = YOLO(a.model)
    model.train(data=a.data, epochs=a.epochs, imgsz=a.imgsz, batch=a.batch,
                project="runs", name="train", exist_ok=True)

    m = model.val()
    print("\n=== HASIL EVALUASI (validation set) ===")
    print(f"Precision : {m.box.mp:.3f}")
    print(f"Recall    : {m.box.mr:.3f}")
    print(f"mAP@0.5   : {m.box.map50:.3f}")
    print(f"mAP@0.5:95: {m.box.map:.3f}")
    print("Bobot terbaik: runs/train/weights/best.pt")


if __name__ == "__main__":
    main()
