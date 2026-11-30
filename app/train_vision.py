"""Treina YOLOv8n-cls em data/vision/{train,val}/{classe}/*.jpg e exporta ONNX
para models/grampo.onnx, que o app/vision.py consome automaticamente.

Estrutura esperada:
    data/vision/
        train/
            Grampo_Ruim/*.jpg
            Grampo_Saudavel/*.jpg
        val/
            Grampo_Ruim/*.jpg
            Grampo_Saudavel/*.jpg

Uso:
    pip install ultralytics
    python -m scripts.train_vision --epochs 50
"""
import argparse, shutil
from pathlib import Path


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/vision", help="raiz do dataset")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--imgsz", type=int, default=224)
    ap.add_argument("--out", default="models/grampo.onnx")
    args = ap.parse_args()

    from ultralytics import YOLO

    m = YOLO("yolov8n-cls.pt")
    m.train(data=args.data, epochs=args.epochs, imgsz=args.imgsz,
            batch=16, project="runs", exist_ok=True)

    runs = sorted(Path("runs/classify").glob("*/weights/best.pt"))
    if not runs:
        raise SystemExit("Nenhum best.pt encontrado em runs/classify/*/weights/")
    best = runs[-1]

    print(f"→ Exportando {best} para ONNX")
    YOLO(str(best)).export(format="onnx", imgsz=args.imgsz, dynamic=False)

    onnx = best.with_suffix(".onnx")
    dst = Path(args.out)
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy(onnx, dst)
    print(f"OK → {dst}")
    print("Reinicie o servidor; /api/health deve mostrar 'onnx:grampo.onnx'")


if __name__ == "__main__":
    main()