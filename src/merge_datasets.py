"""Merge several YOLO datasets into one, remapping classes BY NAME.

Usage:
    python src/merge_datasets.py --config configs/merge.yaml --out-dir datasets/merged --clean
"""
from __future__ import annotations

import argparse
import hashlib
import json
import logging
import shutil
from collections import Counter
from pathlib import Path

import cv2
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TOL = 1e-3


def load_names(data_yaml: Path) -> dict[int, str]:
    if not data_yaml.exists():
        raise SystemExit(f"data.yaml tidak ditemukan: {data_yaml}")
    raw = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    return dict(enumerate(raw)) if isinstance(raw, list) else {int(k): str(v) for k, v in raw.items()}


def read_boxes(path: Path) -> list[tuple[int, float, float, float, float]] | None:
    """Parse a YOLO label file into (cls, xc, yc, w, h). Polygons become bounding boxes.

    Returns None if the file is malformed.
    """
    boxes = []
    for line in path.read_text().splitlines():
        parts = line.split()
        if not parts:
            continue
        try:
            cid = int(parts[0])
            vals = [float(v) for v in parts[1:]]
        except ValueError:
            return None
        if len(vals) == 4:
            x, y, w, h = vals
        elif len(vals) >= 6 and len(vals) % 2 == 0:
            xs, ys = vals[0::2], vals[1::2]
            x1, x2, y1, y2 = min(xs), max(xs), min(ys), max(ys)
            x, y, w, h = (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1
        else:
            return None
        if min(x, y, w, h) < -TOL or max(x, y, w, h) > 1 + TOL or w <= 0 or h <= 0:
            return None
        clamp = lambda v: min(1.0, max(0.0, v))  # noqa: E731
        boxes.append((cid, clamp(x), clamp(y), clamp(w), clamp(h)))
    return boxes


def build_class_map(src: dict, target: list[str]) -> dict[int, int | None]:
    """Source class id -> target class id (None = drop). Fails on unmapped names."""
    names = load_names(Path(src["path"]) / "data.yaml")
    mapping = {str(k).lower().strip(): v for k, v in src["map"].items()}
    tgt_index = {t.lower(): i for i, t in enumerate(target)}

    out: dict[int, int | None] = {}
    missing = []
    for cid, name in names.items():
        key = name.lower().strip()
        if key not in mapping:
            missing.append(name)
            continue
        dest = mapping[key]
        if dest is None:
            out[cid] = None
        elif str(dest).lower() in tgt_index:
            out[cid] = tgt_index[str(dest).lower()]
        else:
            raise SystemExit(f"[{src['tag']}] '{name}' dipetakan ke '{dest}', yang tidak ada di target {target}")
    if missing:
        raise SystemExit(
            f"[{src['tag']}] Kelas ini belum ada di 'map': {missing}. "
            "Petakan ke nama target atau isi null untuk membuangnya."
        )
    logger.info("[%s] kelas sumber: %s", src["tag"], names)
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Merge YOLO datasets by class name")
    ap.add_argument("--config", type=Path, default=Path("configs/merge.yaml"))
    ap.add_argument("--out-dir", type=Path, default=Path("datasets/merged"))
    ap.add_argument("--keep-all-dropped", action="store_true",
                    help="Keep images whose boxes were ALL dropped by the mapping (default: skip)")
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    target: list[str] = cfg["target"]
    sources: list[dict] = cfg["sources"]
    tags = [s["tag"] for s in sources]
    if len(set(tags)) != len(tags):
        raise SystemExit("Nilai 'tag' tiap sumber harus unik")

    out = args.out_dir
    if out.exists() and any(out.iterdir()):
        if not args.clean:
            raise SystemExit(f"{out} sudah berisi data. Pakai --clean untuk menimpa.")
        shutil.rmtree(out)
    (out / "images").mkdir(parents=True)
    (out / "labels").mkdir(parents=True)

    seen_hash: dict[str, str] = {}
    report: dict[str, dict] = {}
    totals: Counter = Counter()

    for src in sources:
        tag, root = src["tag"], Path(src["path"])
        cmap = build_class_map(src, target)
        stat: Counter = Counter()
        inst: Counter = Counter()

        for img in sorted(root.rglob("*")):
            if img.suffix.lower() not in IMAGE_EXTS or img.parent.name != "images":
                continue
            stat["images_found"] += 1
            lbl = img.parent.parent / "labels" / f"{img.stem}.txt"
            if not lbl.exists():
                stat["no_label"] += 1
                continue
            if cv2.imread(str(img)) is None:
                stat["corrupt"] += 1
                continue
            digest = hashlib.md5(img.read_bytes()).hexdigest()
            if digest in seen_hash:
                stat["duplicate"] += 1
                continue
            boxes = read_boxes(lbl)
            if boxes is None:
                stat["bad_label"] += 1
                continue
            unknown = {b[0] for b in boxes if b[0] not in cmap}
            if unknown:
                raise SystemExit(f"[{tag}] {lbl} memakai class id {sorted(unknown)} di luar data.yaml")

            new = []
            for cid, x, y, w, h in boxes:
                dest = cmap[cid]
                if dest is not None:
                    new.append((dest, x, y, w, h))
            if boxes and not new and not args.keep_all_dropped:
                stat["all_boxes_dropped"] += 1
                continue

            name = f"{tag}_{img.name}"
            shutil.copy2(img, out / "images" / name)
            (out / "labels" / f"{tag}_{img.stem}.txt").write_text(
                "".join(f"{c} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in new)
            )
            seen_hash[digest] = name
            stat["kept"] += 1
            if not boxes:
                stat["kept_background"] += 1
            for c, *_ in new:
                inst[target[c]] += 1

        report[tag] = {"images": dict(stat), "instances": {t: inst.get(t, 0) for t in target}}
        totals.update(inst)
        logger.info("[%s] %s", tag, dict(stat))

    logger.info("=== Anotasi per kelas, per sumber ===")
    logger.info(f"{'sumber':<14}" + "".join(f"{t:>10}" for t in target))
    for tag in tags:
        logger.info(f"{tag:<14}" + "".join(f"{report[tag]['instances'][t]:>10}" for t in target))
        absent = [t for t in target if report[tag]["instances"][t] == 0]
        if absent:
            logger.warning("  [%s] TIDAK memuat label: %s. Objek ini mungkin ada di gambar tapi tidak "
                           "berlabel, sehingga model belajar menganggapnya latar belakang.", tag, absent)
    logger.info(f"{'TOTAL':<14}" + "".join(f"{totals.get(t, 0):>10}" for t in target))

    (out / "data.yaml").write_text(
        yaml.safe_dump({"names": dict(enumerate(target))}, sort_keys=False), encoding="utf-8")
    (out / "merge_report.json").write_text(
        json.dumps({"target": target, "sources": report, "total": {t: totals.get(t, 0) for t in target},
                    "unique_images": len(seen_hash)}, indent=2, ensure_ascii=False))
    logger.info("Selesai: %s (%d gambar unik)", out, len(seen_hash))


if __name__ == "__main__":
    main()
