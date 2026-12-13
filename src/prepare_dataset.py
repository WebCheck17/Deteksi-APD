"""Prepare the PPE dataset: optional download, integrity check, split, stats.

Usage:
    python src/prepare_dataset.py --dataset-dir datasets/raw_merged \
        --out-dir datasets/ppe --seed 42

Re-run into an existing output folder:
    python src/prepare_dataset.py ... --clean

Optional Roboflow download (before splitting):
    export ROBOFLOW_API_KEY=xxx
    python src/prepare_dataset.py --download-roboflow \
        --workspace my-ws --project ppe-detection --version 1 \
        --dataset-dir datasets/raw
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import random
import shutil
from collections import Counter
from pathlib import Path

import cv2
import yaml

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


class ClassIdError(ValueError):
    """Raised when a label uses a class id outside the data.yaml range."""


def load_class_names(data_yaml: Path) -> dict[int, str]:
    """Read class names from data.yaml (dict or list form); ids must be 0..n-1."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml tidak ditemukan: {data_yaml}")
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))
    raw = cfg.get("names")
    if raw is None:
        raise ValueError(f"{data_yaml} tidak punya kunci 'names'")
    if isinstance(raw, list):
        names = dict(enumerate(raw))
    else:
        names = {int(k): str(v) for k, v in raw.items()}
    if sorted(names) != list(range(len(names))):
        raise ValueError(f"ID kelas harus berurutan 0..{len(names) - 1}, dapat {sorted(names)}")
    return names


def download_from_roboflow(workspace: str, project: str, version: int,
                           out_dir: Path) -> None:
    """Download a YOLO-formatted dataset from Roboflow Universe."""
    try:
        from roboflow import Roboflow
    except ImportError as exc:
        raise RuntimeError(
            "Paket 'roboflow' belum terinstall. Jalankan: pip install roboflow"
        ) from exc

    api_key = os.environ.get("ROBOFLOW_API_KEY")
    if not api_key:
        raise RuntimeError("Set environment variable ROBOFLOW_API_KEY dulu.")
    rf = Roboflow(api_key=api_key)
    ds = rf.workspace(workspace).project(project).version(version)
    ds.download("yolov8", location=str(out_dir))
    logger.info("Dataset %s/%s v%d terdownload ke %s", workspace, project, version, out_dir)


def read_label_file(label_path: Path, num_classes: int) -> list[list[float]]:
    """Parse one YOLO label file. Returns list of [cls, x, y, w, h]."""
    boxes: list[list[float]] = []
    for line_no, line in enumerate(label_path.read_text().splitlines(), start=1):
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) != 5:
            raise ValueError(f"{label_path}:{line_no} -> 5 kolom wajib, dapat {len(parts)}")
        cls = int(parts[0])
        coords = list(map(float, parts[1:]))
        if not (0 <= cls < num_classes):
            raise ClassIdError(
                f"{label_path}:{line_no} -> class id {cls} di luar 0..{num_classes - 1}"
            )
        if not all(0.0 <= c <= 1.0 for c in coords):
            raise ValueError(f"{label_path}:{line_no} -> koordinat bbox di luar [0,1]")
        boxes.append([cls] + coords)
    return boxes


def validate_dataset(root: Path, num_classes: int,
                     keep_empty: bool = True) -> tuple[dict, list[Path]]:
    """Check images/labels integrity WITHOUT deleting anything from the source.

    Corrupt images, missing labels, and malformed labels are skipped (excluded
    from the split). A class id outside the valid range is treated as fatal,
    because it usually means labels were not remapped; the run aborts.

    Returns (stats, list of valid image paths).
    """
    images_dir = root / "images"
    labels_dir = root / "labels"
    if not images_dir.exists() or not labels_dir.exists():
        raise FileNotFoundError(f"Struktur {root} harus berisi images/ dan labels/")

    class_counts: Counter = Counter()
    skipped: list[str] = []
    bad_class_ids: Counter = Counter()
    valid: list[Path] = []
    empty_labels = 0
    num_images = 0

    for img_path in sorted(images_dir.iterdir()):
        if img_path.suffix.lower() not in IMAGE_EXTS:
            continue
        num_images += 1

        img = cv2.imread(str(img_path))
        if img is None or img.size == 0:
            logger.warning("Gambar korup dilewati: %s", img_path.name)
            skipped.append(img_path.name)
            continue

        label_path = labels_dir / f"{img_path.stem}.txt"
        if not label_path.exists():
            logger.warning("Label hilang untuk %s, dilewati", img_path.name)
            skipped.append(img_path.name)
            continue

        try:
            boxes = read_label_file(label_path, num_classes)
        except ClassIdError as exc:
            cid = str(exc).split("class id ")[1].split(" ")[0]
            bad_class_ids[cid] += 1
            continue
        except ValueError as exc:
            logger.warning("Label tidak valid (%s), dilewati", exc)
            skipped.append(img_path.name)
            continue

        if not boxes:
            empty_labels += 1
            if not keep_empty:
                skipped.append(img_path.name)
                continue

        for b in boxes:
            class_counts[int(b[0])] += 1
        valid.append(img_path)

    if bad_class_ids:
        raise RuntimeError(
            f"Ditemukan label dengan class id di luar 0..{num_classes - 1} "
            f"(id: jumlah file) = {dict(bad_class_ids)}. "
            "Remap label dulu (mis. python remap_labels.py <folder>). "
            "Tidak ada file yang dihapus."
        )

    stats = {
        "num_images": num_images,
        "num_valid_images": len(valid),
        "empty_label_files": empty_labels,
        "skipped_files": skipped,
        "class_counts": {str(k): v for k, v in sorted(class_counts.items())},
    }
    return stats, valid


def split_dataset(images: list[Path], labels_dir: Path, out_dir: Path, seed: int,
                  ratios: tuple[float, float, float] = (0.7, 0.2, 0.1)) -> dict:
    """Shuffle with a fixed seed, then copy images + labels into train/val/test."""
    if not images:
        raise RuntimeError("Tidak ada gambar valid untuk di-split")

    imgs = sorted(images)
    rng = random.Random(seed)
    rng.shuffle(imgs)

    n = len(imgs)
    n_train = int(n * ratios[0])
    n_val = int(n * ratios[1])
    splits = {
        "train": imgs[:n_train],
        "val": imgs[n_train:n_train + n_val],
        "test": imgs[n_train + n_val:],
    }

    for split_name, files in splits.items():
        for sub in ("images", "labels"):
            (out_dir / split_name / sub).mkdir(parents=True, exist_ok=True)
        for img_path in files:
            label_path = labels_dir / f"{img_path.stem}.txt"
            shutil.copy2(img_path, out_dir / split_name / "images" / img_path.name)
            shutil.copy2(label_path, out_dir / split_name / "labels" / label_path.name)
        logger.info("Split %-5s: %d gambar", split_name, len(files))

    return {k: len(v) for k, v in splits.items()}


def class_distribution(split_dir: Path, num_classes: int) -> dict[int, int]:
    """Count instances per class in a split (for imbalance report)."""
    counts: Counter = Counter()
    for label_path in sorted((split_dir / "labels").glob("*.txt")):
        try:
            for b in read_label_file(label_path, num_classes):
                counts[int(b[0])] += 1
        except ValueError:
            continue
    return {i: counts.get(i, 0) for i in range(num_classes)}


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare PPE dataset")
    parser.add_argument("--dataset-dir", type=Path, default=Path("datasets/raw"))
    parser.add_argument("--out-dir", type=Path, default=Path("datasets/ppe"))
    parser.add_argument("--data-yaml", type=Path, default=Path("configs/data.yaml"))
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--clean", action="store_true",
                        help="Hapus --out-dir lebih dulu jika sudah ada")
    parser.add_argument("--download-roboflow", action="store_true")
    parser.add_argument("--workspace", type=str, default="")
    parser.add_argument("--project", type=str, default="")
    parser.add_argument("--version", type=int, default=1)
    args = parser.parse_args()

    names = load_class_names(args.data_yaml)
    num_classes = len(names)
    logger.info("Kelas (%d): %s", num_classes, names)

    if args.download_roboflow:
        download_from_roboflow(args.workspace, args.project, args.version, args.dataset_dir)

    logger.info("=== Validasi integritas ===")
    stats, valid_images = validate_dataset(args.dataset_dir, num_classes)
    logger.info(json.dumps(stats, indent=2))

    if args.out_dir.exists() and any(args.out_dir.iterdir()):
        if not args.clean:
            raise SystemExit(
                f"{args.out_dir} sudah berisi data. Jalankan dengan --clean "
                "agar split lama dihapus dulu."
            )
        shutil.rmtree(args.out_dir)
        logger.info("Output lama dihapus: %s", args.out_dir)

    logger.info("=== Split 70/20/10 (seed=%d) ===", args.seed)
    split_counts = split_dataset(
        valid_images, args.dataset_dir / "labels", args.out_dir, args.seed
    )
    logger.info("Split counts: %s", split_counts)

    logger.info("=== Distribusi kelas (train) ===")
    dist = class_distribution(args.out_dir / "train", num_classes)
    dist_named = {names[k]: v for k, v in dist.items()}
    logger.info(json.dumps(dist_named, indent=2))
    (args.out_dir / "class_distribution.json").write_text(
        json.dumps({"train": dist_named, "split_counts": split_counts}, indent=2)
    )
    logger.info("Selesai. Dataset siap di %s", args.out_dir)


if __name__ == "__main__":
    main()