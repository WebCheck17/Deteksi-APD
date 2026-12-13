"""Export trained model to ONNX / TensorRT / TFLite and benchmark latency.

Usage:
    python src/export_model.py --weights runs/detect/train/weights/best.pt --format onnx
    python src/export_model.py --weights best.pt --format all --benchmark
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import numpy as np
import torch

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Export & benchmark PPE model")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--format", type=str, default="onnx",
                   choices=["onnx", "engine", "tflite", "all"])
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--benchmark", action="store_true")
    p.add_argument("--benchmark-runs", type=int, default=100)
    return p.parse_args()


def export(model, fmt: str, imgsz: int) -> Path | None:
    kwargs: dict = {"format": fmt, "imgsz": imgsz}
    if fmt == "onnx":
        kwargs["dynamic"] = True   # dynamic batch/width/height axes
    elif fmt == "engine":
        kwargs["half"] = True      # TensorRT FP16
    elif fmt == "tflite":
        kwargs["int8"] = True      # TFLite INT8 (aktifkan juga data= untuk kalibrasi)
    try:
        out = model.export(**kwargs)
        logger.info("Export %s sukses: %s", fmt, out)
        return Path(out)
    except Exception as exc:  # noqa: BLE001
        logger.error("Export %s gagal: %s", fmt, exc)
        return None


def benchmark_pytorch(model, imgsz: int, runs: int, device: str) -> float:
    dummy = torch.randn(1, 3, imgsz, imgsz, device=device)
    with torch.no_grad():
        for _ in range(10):   # warmup
            model.predict(dummy, imgsz=imgsz, verbose=False)
        t0 = time.perf_counter()
        for _ in range(runs):
            model.predict(dummy, imgsz=imgsz, verbose=False)
        dt = (time.perf_counter() - t0) / runs
    logger.info("PyTorch [%s] : %.2f ms/frame (%.1f FPS)", device, dt * 1e3, 1.0 / dt)
    return dt


def benchmark_onnx(onnx_path: Path, imgsz: int, runs: int) -> float | None:
    try:
        import onnxruntime as ort
    except ImportError:
        logger.warning("onnxruntime tidak terinstall, skip benchmark ONNX")
        return None
    providers = ["CUDAExecutionProvider", "CPUExecutionProvider"]
    sess = ort.InferenceSession(str(onnx_path), providers=providers)
    inp = sess.get_inputs()[0].name
    dummy = np.random.randn(1, 3, imgsz, imgsz).astype(np.float32)
    for _ in range(10):
        sess.run(None, {inp: dummy})
    t0 = time.perf_counter()
    for _ in range(runs):
        sess.run(None, {inp: dummy})
    dt = (time.perf_counter() - t0) / runs
    used = [p for p in providers if p in sess.get_providers()]
    logger.info("ONNX %s: %.2f ms/frame (%.1f FPS)", used, dt * 1e3, 1.0 / dt)
    return dt


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f"Weights tidak ada: {args.weights}")
    from ultralytics import YOLO
    model = YOLO(str(args.weights))

    formats = ["onnx", "engine", "tflite"] if args.format == "all" else [args.format]
    exported: dict[str, Path] = {}
    for fmt in formats:
        out = export(model, fmt, args.imgsz)
        if out:
            exported[fmt] = out

    if args.benchmark:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        pt = benchmark_pytorch(model, args.imgsz, args.benchmark_runs, device)
        if "onnx" in exported:
            onnx_dt = benchmark_onnx(exported["onnx"], args.imgsz, args.benchmark_runs)
            if onnx_dt:
                logger.info("Speedup ONNX vs PyTorch: %.2fx", pt / onnx_dt)

    logger.info("Rekomendasi: yolov8n -> edge (Jetson Nano/Raspberry Pi 5), "
                "yolov8s/m -> server GPU, yolov8m -> akurasi maksimum.")


if __name__ == "__main__":
    main()