"""Run PPE detection on image / folder / video / webcam / RTSP stream,
with person-level violation coloring, FPS overlay, ByteTrack tracking,
and CSV violation logging.

Usage:
    python src/predict.py --source 0 --weights runs/detect/train/weights/best.pt
    python src/predict.py --source rtsp://admin:pass@192.168.1.10:554/stream
    python src/predict.py --source datasets/ppe/test/images --save
"""
from __future__ import annotations

import argparse
import logging
import time
from pathlib import Path

import cv2
import yaml
from ultralytics import YOLO

from violation_logic import Detection, PPEValidator, ViolationLogger, TelegramNotifier

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp"}
COLOR_COMPLIANT = (0, 200, 0)    # green
COLOR_VIOLATION = (0, 0, 255)    # red
COLOR_PPE = (255, 180, 0)        # orange-ish for PPE items
COLOR_TEXT = (255, 255, 255)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="PPE inference")
    p.add_argument("--source", type=str, required=True,
                   help="path gambar/folder/video, '0' untuk webcam, atau URL RTSP")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--conf", type=float, default=0.4)
    p.add_argument("--iou", type=float, default=0.5)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--zone", type=str, default="default")
    p.add_argument("--rules", type=Path, default=Path("configs/zones.yaml"))
    p.add_argument("--save", action="store_true", help="simpan hasil beranotasi")
    p.add_argument("--show", action="store_true", help="tampilkan jendela preview")
    p.add_argument("--out-dir", type=Path, default=Path("runs/predict"))
    return p.parse_args()


def load_class_names(weights: Path) -> dict[int, str]:
    """Read class names from the data.yaml used in training (best-effort)."""
    data_yaml = Path("configs/data.yaml")
    if data_yaml.exists():
        cfg = yaml.safe_load(data_yaml.read_text())
        return {int(k): v for k, v in cfg["names"].items()}
    logger.warning("data.yaml tidak ditemukan, gunakan indeks kelas mentah")
    return {}


def result_to_detections(result, names: dict[int, str]) -> list[Detection]:
    dets: list[Detection] = []
    if result.boxes is None:
        return dets
    for b in result.boxes:
        tid = int(b.id[0]) if b.id is not None else None
        cls_id = int(b.cls[0])
        dets.append(Detection(
            cls_id=cls_id,
            label=names.get(cls_id, str(cls_id)),
            conf=float(b.conf[0]),
            bbox=tuple(float(v) for v in b.xyxy[0].tolist()),
            track_id=tid,
        ))
    return dets


def draw_frame(frame, detections: list[Detection],
               violations_by_track: dict[int, list[str]], fps: float) -> None:
    persons = {d.track_id: d for d in detections if d.label == "person"}
    for det in detections:
        x1, y1, x2, y2 = (int(v) for v in det.bbox)
        if det.label == "person":
            viols = violations_by_track.get(det.track_id, [])
            color = COLOR_VIOLATION if viols else COLOR_COMPLIANT
            tag = f"person #{det.track_id}" + (f" | {','.join(viols)}" if viols else " | OK")
        else:
            color = COLOR_PPE
            tag = f"{det.label} {det.conf:.2f}"
        cv2.rectangle(frame, (x1, y1), (x2, y2), color, 2)
        cv2.putText(frame, tag, (x1, max(15, y1 - 6)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2, cv2.LINE_AA)
    cv2.putText(frame, f"FPS: {fps:.1f}", (10, 30),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_TEXT, 2, cv2.LINE_AA)
    # violation counter
    total_v = sum(len(v) for v in violations_by_track.values())
    cv2.putText(frame, f"Pelanggaran: {total_v}", (10, 65),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, COLOR_VIOLATION, 2, cv2.LINE_AA)


def process_image(model, validator, vlogger, notifier, img_path: Path,
                  args, names: dict[int, str], out_dir: Path) -> None:
    frame = cv2.imread(str(img_path))
    if frame is None:
        logger.warning("Tidak bisa membaca %s", img_path)
        return
    res = model.predict(frame, imgsz=args.imgsz, conf=args.conf,
                        iou=args.iou, verbose=False)[0]
    dets = result_to_detections(res, names)
    events = validator.update(dets, zone=args.zone)
    viol_map: dict[int, list[str]] = {}
    for e in events:
        viol_map.setdefault(e.track_id, []).append(e.violation_type)
    draw_frame(frame, dets, viol_map, fps=0.0)
    if args.save:
        out_path = out_dir / f"{img_path.stem}_annotated{img_path.suffix}"
        cv2.imwrite(str(out_path), frame)
        logger.info("Hasil disimpan: %s", out_path)
    if args.show:
        cv2.imshow("PPE Detection", frame)
        cv2.waitKey(0)
        cv2.destroyAllWindows()


def process_stream(model, validator, vlogger, notifier, source: str,
                   args, names: dict[int, str], out_dir: Path) -> None:
    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise RuntimeError(f"Kamera/stream tidak bisa dibuka: {source}")
    fps_src = cap.get(cv2.CAP_PROP_FPS) or 25.0
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    writer = None
    if args.save:
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        out_path = out_dir / f"annotated_{int(time.time())}.mp4"
        writer = cv2.VideoWriter(str(out_path), fourcc, fps_src, (w, h))
        logger.info("Menyimpan video ke %s", out_path)

    snap_dir = out_dir / "snapshots"
    snap_dir.mkdir(parents=True, exist_ok=True)
    ema_fps = 0.0
    frame_idx = 0
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                logger.info("Stream berakhir / frame kosong")
                break
            t0 = time.perf_counter()
            res = model.track(frame, imgsz=args.imgsz, conf=args.conf,
                              iou=args.iou, persist=True,
                              tracker="bytetrack.yaml", verbose=False)[0]
            dets = result_to_detections(res, names)
            events = validator.update(dets, zone=args.zone)

            viol_map: dict[int, list[str]] = {}
            for e in events:
                snap = snap_dir / f"{e.violation_type}_id{e.track_id}_{e.timestamp.replace(':','-')}.jpg"
                cv2.imwrite(str(snap), frame)
                e.snapshot_path = str(snap)
                vlogger.log(e)
                notifier.send(f"⚠️ Pelanggaran APD: {e.violation_type} "
                              f"(track #{e.track_id}, conf={e.confidence:.2f})")
                viol_map.setdefault(e.track_id, []).append(e.violation_type)

            # also color persons with on-going (filtered) violations
            for d in dets:
                if d.label == "person" and d.track_id is not None:
                    st = validator._state(d.track_id)  # ongoing consecutive counts
                    if any(c >= validator.min_consecutive for c in st.consecutive.values()):
                        viol_map.setdefault(d.track_id, []).extend(
                            v for v in st.consecutive if v not in viol_map.get(d.track_id, []))

            dt = time.perf_counter() - t0
            inst_fps = 1.0 / max(dt, 1e-6)
            ema_fps = inst_fps if ema_fps == 0 else 0.9 * ema_fps + 0.1 * inst_fps

            draw_frame(frame, dets, viol_map, ema_fps)
            if writer:
                writer.write(frame)
            if args.show:
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            frame_idx += 1
            if frame_idx % 100 == 0:
                logger.info("Frame %d | FPS: %.1f | pelanggaran total: %d",
                            frame_idx, ema_fps,
                            sum(len(v) for v in viol_map.values()))
    finally:
        cap.release()
        if writer:
            writer.release()
        cv2.destroyAllWindows()


def main() -> None:
    args = parse_args()
    if not args.weights.exists():
        raise FileNotFoundError(f"Weights tidak ditemukan: {args.weights}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    names = load_class_names(args.weights)
    model = YOLO(str(args.weights))
    validator = PPEValidator(args.rules)
    vlogger = ViolationLogger(args.out_dir / "violations.csv")
    notifier = TelegramNotifier(token="", chat_id="", enabled=False)

    src = args.source
    src_path = Path(src)
    if src.isdigit():
        process_stream(model, validator, vlogger, notifier, int(src), args, names, args.out_dir)
    elif src.startswith("rtsp://") or (src_path.exists() and src_path.suffix.lower()
                                        not in IMAGE_EXTS and src_path.is_file()):
        process_stream(model, validator, vlogger, notifier, src, args, names, args.out_dir)
    elif src_path.is_dir():
        for img in sorted(src_path.iterdir()):
            if img.suffix.lower() in IMAGE_EXTS:
                process_image(model, validator, vlogger, notifier, img, args, names, args.out_dir)
    elif src_path.exists():
        process_image(model, validator, vlogger, notifier, src_path, args, names, args.out_dir)
    else:
        raise FileNotFoundError(f"Source tidak dikenal: {src}")
    logger.info("Log pelanggaran: %s", args.out_dir / "violations.csv")


if __name__ == "__main__":
    main()