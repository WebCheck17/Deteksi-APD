"""Crop every YOLO box of a split dataset into its own image (one image = one object).

Splits are inherited from the source dataset (e.g. datasets/ppe_v3), so crops of the same
photo never end up in different splits. Output layout (also valid for YOLOv8-cls):

    <out-dir>/<split>/<class>/<image-stem>_<box-index>.jpg
    <out-dir>/crops_manifest.csv

Usage:
    python src/crop_dataset.py --source datasets/ppe_v3 --out-dir datasets/ppe_v3_crops --clean
"""
from __future__ import annotations

import argparse
import csv
import logging
import shutil
from collections import Counter
from pathlib import Path

import cv2
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def load_names(data_yaml: Path) -> dict[int, str]:
    raw = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    return dict(enumerate(raw)) if isinstance(raw, list) else {int(k): str(v) for k, v in raw.items()}


def main() -> None:
    ap = argparse.ArgumentParser(description="Crop each annotation into its own image")
    ap.add_argument("--source", type=Path, default=Path("datasets/ppe_v3"))
    ap.add_argument("--out-dir", type=Path, default=Path("datasets/ppe_v3_crops"))
    ap.add_argument("--pad", type=float, default=0.05, help="Padding around each box (fraction of box size)")
    ap.add_argument("--min-size", type=int, default=24, help="Skip crops with a side shorter than this (px)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    ap.add_argument("--clean", action="store_true", help="Delete --out-dir first if it exists")
    args = ap.parse_args()

    names = load_names(args.source / "data.yaml")
    out = args.out_dir
    if out.exists() and any(out.iterdir()):
        if not args.clean:
            raise SystemExit(f"{out} sudah berisi data. Pakai --clean untuk menimpa.")
        shutil.rmtree(out)
    out.mkdir(parents=True, exist_ok=True)

    kept: dict[str, Counter] = {s: Counter() for s in SPLITS}
    skipped: Counter = Counter()
    rows: list[list] = []

    for split in SPLITS:
        img_dir, lbl_dir = args.source / split / "images", args.source / split / "labels"
        if not img_dir.exists():
            raise SystemExit(f"Folder tidak ada: {img_dir}")
        for img_path in sorted(p for p in img_dir.iterdir() if p.suffix.lower() in IMAGE_EXTS):
            lbl = lbl_dir / f"{img_path.stem}.txt"
            if not lbl.exists():
                continue
            img = cv2.imread(str(img_path))
            if img is None:
                logger.warning("Gambar korup dilewati: %s", img_path.name)
                continue
            H, W = img.shape[:2]
            lines = [ln.split() for ln in lbl.read_text().splitlines() if ln.strip()]
            for idx, parts in enumerate(lines):
                if len(parts) != 5:
                    continue
                cid = int(parts[0])
                xc, yc, bw, bh = (float(v) for v in parts[1:])
                w, h = bw * W, bh * H
                x1 = int(max(0, round(xc * W - w / 2 - args.pad * w)))
                y1 = int(max(0, round(yc * H - h / 2 - args.pad * h)))
                x2 = int(min(W, round(xc * W + w / 2 + args.pad * w)))
                y2 = int(min(H, round(yc * H + h / 2 + args.pad * h)))
                if min(x2 - x1, y2 - y1) < args.min_size:
                    skipped[names[cid]] += 1
                    continue
                cls_dir = out / split / names[cid]
                cls_dir.mkdir(parents=True, exist_ok=True)
                fname = f"{img_path.stem}_{idx:03d}.jpg"
                cv2.imwrite(str(cls_dir / fname), img[y1:y2, x1:x2],
                            [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                kept[split][names[cid]] += 1
                rows.append([f"{split}/{names[cid]}/{fname}", split, names[cid],
                             img_path.name, idx, x2 - x1, y2 - y1])
        logger.info("Split %s selesai: %d crop", split, sum(kept[split].values()))

    with open(out / "crops_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop", "split", "class", "source_image", "box_index", "width", "height"])
        w.writerows(rows)

    logger.info("=== Jumlah crop per kelas (1 crop = 1 objek) ===")
    logger.info("%-10s %7s %7s %7s %8s %8s", "kelas", "train", "val", "test", "TOTAL", "dilewati")
    grand = 0
    for cname in names.values():
        tr, va, te = (kept[s][cname] for s in SPLITS)
        grand += tr + va + te
        logger.info("%-10s %7d %7d %7d %8d %8d", cname, tr, va, te, tr + va + te, skipped[cname])
    logger.info("TOTAL crop: %d | dilewati karena < %d px: %d", grand, args.min_size, sum(skipped.values()))
    logger.info("Selesai: %s", out)


if __name__ == "__main__":
    main()