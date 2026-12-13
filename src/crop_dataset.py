"""Crop every YOLO box of a split dataset into its own image (one image = one object).

Splits are inherited from the source dataset (e.g. datasets/ppe_v3), so crops of the same
photo never end up in different splits. Output layout (also valid for YOLOv8-cls):

    <out-dir>/<split>/<class>/<image-stem>_<box-index>.jpg
    <out-dir>/crops_manifest.csv

Usage:
    python src/crop_dataset.py --source datasets/ppe_v3 --out-dir datasets/ppe_v3_crops --clean
    python src/crop_dataset.py --classes person --out-dir datasets/ppe_v3_person --clean   # hanya person

With --classes the other classes are not cropped, but boxes of the other classes that lie
inside a cropped box are recorded as attributes in crops_manifest.csv (e.g. a person crop
gets helmet=1, no_vest=1), so each person image keeps its PPE status.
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
    ap.add_argument("--classes", nargs="*", default=None, help="Kelas yang di-crop (default: semua), mis. --classes person")
    ap.add_argument("--attr-min", type=float, default=0.5,
                    help="Kotak kelas lain dicatat sebagai atribut bila >= segini luasnya ada di dalam kotak crop")
    ap.add_argument("--pad", type=float, default=0.05, help="Padding around each box (fraction of box size)")
    ap.add_argument("--min-size", type=int, default=24, help="Skip crops with a side shorter than this (px)")
    ap.add_argument("--quality", type=int, default=95, help="JPEG quality")
    ap.add_argument("--clean", action="store_true", help="Delete --out-dir first if it exists")
    args = ap.parse_args()

    names = load_names(args.source / "data.yaml")
    wanted = set(args.classes) if args.classes else set(names.values())
    unknown = wanted - set(names.values())
    if unknown:
        raise SystemExit(f"Kelas tidak ada di data.yaml: {sorted(unknown)}. Tersedia: {list(names.values())}")
    attr_names = [n for n in names.values() if n not in wanted] if args.classes else []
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
            boxes = []   # (idx, class id, x1, y1, x2, y2) dalam piksel, tanpa padding
            for idx, parts in enumerate(lines):
                if len(parts) != 5:
                    continue
                xc, yc, bw, bh = (float(v) for v in parts[1:])
                boxes.append((idx, int(parts[0]), (xc - bw / 2) * W, (yc - bh / 2) * H,
                              (xc + bw / 2) * W, (yc + bh / 2) * H))
            for idx, cid, bx1, by1, bx2, by2 in boxes:
                if names[cid] not in wanted:
                    continue
                w, h = bx2 - bx1, by2 - by1
                x1 = int(max(0, round(bx1 - args.pad * w))); y1 = int(max(0, round(by1 - args.pad * h)))
                x2 = int(min(W, round(bx2 + args.pad * w))); y2 = int(min(H, round(by2 + args.pad * h)))
                if min(x2 - x1, y2 - y1) < args.min_size:
                    skipped[names[cid]] += 1
                    continue
                cls_dir = out / split / names[cid]
                cls_dir.mkdir(parents=True, exist_ok=True)
                fname = f"{img_path.stem}_{idx:03d}.jpg"
                cv2.imwrite(str(cls_dir / fname), img[y1:y2, x1:x2], [cv2.IMWRITE_JPEG_QUALITY, args.quality])
                kept[split][names[cid]] += 1
                attrs = {n: 0 for n in attr_names}
                for j, c2, ax1, ay1, ax2, ay2 in boxes:
                    if j == idx or names[c2] in wanted or names[c2] not in attrs:
                        continue
                    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
                    if inter / max(1e-9, (ax2 - ax1) * (ay2 - ay1)) >= args.attr_min:
                        attrs[names[c2]] = 1
                rows.append([f"{split}/{names[cid]}/{fname}", split, names[cid], img_path.name, idx,
                             x2 - x1, y2 - y1] + [attrs[n] for n in attr_names])
        logger.info("Split %s selesai: %d crop", split, sum(kept[split].values()))

    with open(out / "crops_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["crop", "split", "class", "source_image", "box_index", "width", "height"] + attr_names)
        w.writerows(rows)

    logger.info("=== Jumlah crop per kelas (1 crop = 1 objek) ===")
    logger.info("%-10s %7s %7s %7s %8s %8s", "kelas", "train", "val", "test", "TOTAL", "dilewati")
    grand = 0
    for cname in (n for n in names.values() if n in wanted):
        tr, va, te = (kept[s][cname] for s in SPLITS)
        grand += tr + va + te
        logger.info("%-10s %7d %7d %7d %8d %8d", cname, tr, va, te, tr + va + te, skipped[cname])
    logger.info("TOTAL crop: %d | dilewati karena < %d px: %d", grand, args.min_size, sum(skipped.values()))
    logger.info("Selesai: %s", out)


if __name__ == "__main__":
    main()