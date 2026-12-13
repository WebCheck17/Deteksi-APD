"""Add `person` boxes to a merged YOLO dataset using a COCO-pretrained detector (pseudo-labels).

Neither source dataset labels people, so a COCO model (class 0 = person) fills that class.
The source folder is NOT modified: a copy with the extra labels is written to --out-dir.

Usage:
    python src/add_person_labels.py --source datasets/merged --out-dir datasets/merged_p \
        --model yolov8s.pt --conf 0.4 --device cpu --clean

Review runs/person_preview.jpg (lowest-confidence images) before trusting the labels.
"""
from __future__ import annotations

import argparse
import csv
import logging
import shutil
from pathlib import Path

import cv2
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

IMG_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def load_names(path: Path) -> dict[int, str]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))["names"]
    return dict(enumerate(raw)) if isinstance(raw, list) else {int(k): str(v) for k, v in raw.items()}


def predict_boxes(model, paths: list[Path], conf: float, imgsz: int, device: str) -> list[np.ndarray]:
    """Return, per image, an array of [xc, yc, w, h, conf] (normalized) for COCO class 0."""
    results = model.predict([str(p) for p in paths], classes=[0], conf=conf, imgsz=imgsz,
                            device=device, verbose=False)
    out = []
    for r in results:
        if r.boxes is None or len(r.boxes) == 0:
            out.append(np.zeros((0, 5), dtype=float))
            continue
        xywhn = np.asarray(r.boxes.xywhn.cpu().numpy(), dtype=float)
        cf = np.asarray(r.boxes.conf.cpu().numpy(), dtype=float).reshape(-1, 1)
        out.append(np.hstack([xywhn, cf]))
    return out


def preview_sheet(rows: list[dict], out: Path, n: int = 12, cell: int = 360, cols: int = 4) -> None:
    """Contact sheet of the images whose weakest person box has the lowest confidence."""
    pick = sorted((r for r in rows if r["n_person"] > 0), key=lambda r: r["min_conf"])[:n]
    cells = []
    for r in pick:
        img = cv2.imread(str(r["img"]))
        if img is None:
            continue
        h, w = img.shape[:2]
        for xc, yc, bw, bh, c in r["boxes"]:
            p1 = (int((xc - bw / 2) * w), int((yc - bh / 2) * h))
            p2 = (int((xc + bw / 2) * w), int((yc + bh / 2) * h))
            cv2.rectangle(img, p1, p2, (0, 200, 0), 3)
            cv2.putText(img, f"{c:.2f}", (p1[0], max(14, p1[1] - 4)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 0), 2)
        s = cell / max(h, w)
        img = cv2.resize(img, (max(1, int(w * s)), max(1, int(h * s))))
        canvas = np.full((cell, cell, 3), 255, np.uint8)
        canvas[:img.shape[0], :img.shape[1]] = img
        cells.append(canvas)
    if not cells:
        return
    while len(cells) % cols:
        cells.append(np.full((cell, cell, 3), 255, np.uint8))
    sheet = np.vstack([np.hstack(cells[i:i + cols]) for i in range(0, len(cells), cols)])
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)


def main() -> None:
    ap = argparse.ArgumentParser(description="Add person pseudo-labels with a COCO model")
    ap.add_argument("--source", type=Path, default=Path("datasets/merged"))
    ap.add_argument("--out-dir", type=Path, default=Path("datasets/merged_p"))
    ap.add_argument("--model", default="yolov8s.pt")
    ap.add_argument("--conf", type=float, default=0.4)
    ap.add_argument("--imgsz", type=int, default=640)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--batch", type=int, default=16)
    ap.add_argument("--min-area", type=float, default=0.003,
                    help="Ignore boxes smaller than this fraction of the image")
    ap.add_argument("--class-name", default="person")
    ap.add_argument("--force", action="store_true",
                    help="Add boxes even to images that already have person labels")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    names = load_names(args.source / "data.yaml")
    inv = {v: k for k, v in names.items()}
    if args.class_name not in inv:
        raise SystemExit(f"Kelas '{args.class_name}' tidak ada di {args.source / 'data.yaml'}: {names}")
    pid = inv[args.class_name]

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        if not args.clean:
            raise SystemExit(f"{args.out_dir} sudah berisi data. Pakai --clean untuk menimpa.")
        shutil.rmtree(args.out_dir)
    (args.out_dir / "images").mkdir(parents=True)
    (args.out_dir / "labels").mkdir(parents=True)

    images = sorted(p for p in (args.source / "images").iterdir() if p.suffix.lower() in IMG_EXTS)
    if not images:
        raise SystemExit(f"Tidak ada gambar di {args.source / 'images'}")

    from ultralytics import YOLO  # imported late so the file can be tested without the package
    model = YOLO(args.model)
    logger.info("Model %s | %d gambar | conf %.2f | device %s", args.model, len(images), args.conf, args.device)

    rows: list[dict] = []
    skipped_existing = 0
    for i in range(0, len(images), args.batch):
        chunk = images[i:i + args.batch]
        preds = predict_boxes(model, chunk, args.conf, args.imgsz, args.device)
        for img, boxes in zip(chunk, preds):
            lbl = args.source / "labels" / f"{img.stem}.txt"
            old = lbl.read_text().splitlines() if lbl.exists() else []
            old = [l for l in old if l.strip()]
            has_person = any(l.split()[0] == str(pid) for l in old)
            keep = boxes[(boxes[:, 2] * boxes[:, 3]) >= args.min_area] if len(boxes) else boxes
            if has_person and not args.force:
                keep = np.zeros((0, 5))
                skipped_existing += 1
            new = [f"{pid} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}" for b in keep]
            shutil.copy2(img, args.out_dir / "images" / img.name)
            (args.out_dir / "labels" / f"{img.stem}.txt").write_text(
                "".join(l + "\n" for l in old + new))
            rows.append({"img": img, "n_person": len(keep), "boxes": keep,
                         "min_conf": float(keep[:, 4].min()) if len(keep) else 1.0,
                         "max_conf": float(keep[:, 4].max()) if len(keep) else 0.0})
        if (i // args.batch) % 10 == 0:
            logger.info("Diproses %d/%d", min(i + args.batch, len(images)), len(images))

    shutil.copy2(args.source / "data.yaml", args.out_dir / "data.yaml")
    for extra in ("merge_report.json",):
        if (args.source / extra).exists():
            shutil.copy2(args.source / extra, args.out_dir / extra)

    with open(args.out_dir / "person_report.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "n_person", "min_conf", "max_conf"])
        for r in rows:
            w.writerow([r["img"].name, r["n_person"], f"{r['min_conf']:.3f}", f"{r['max_conf']:.3f}"])
    preview_sheet(rows, Path("runs") / "person_preview.jpg")

    total = sum(r["n_person"] for r in rows)
    with_p = sum(1 for r in rows if r["n_person"] > 0)
    low = sum(1 for r in rows if 0 < r["n_person"] and r["min_conf"] < 0.5)
    logger.info("=== Ringkasan ===")
    logger.info("Kotak person ditambah: %d | gambar dengan person: %d/%d | tanpa person: %d",
                total, with_p, len(rows), len(rows) - with_p)
    logger.info("Gambar dengan kotak confidence < 0.5: %d | dilewati (sudah ada person): %d",
                low, skipped_existing)
    logger.info("Hasil: %s | laporan: person_report.csv | preview: runs/person_preview.jpg", args.out_dir)


if __name__ == "__main__":
    main()