"""Train YOLOv8 on the PPE dataset.

Usage:
    python src/train.py --model yolov8n --epochs 50 --device cpu
    python src/train.py --model yolov8s --epochs 100 --imgsz 640 --device 0
    python src/train.py --model yolov8s --freeze-backbone
    python src/train.py --resume
"""
from __future__ import annotations

import argparse
import itertools
import json
import logging
import shutil
from pathlib import Path

import torch
import ultralytics
import yaml
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

SEED = 42
VALID_MODELS = {"yolov8n.pt", "yolov8s.pt", "yolov8m.pt"}
IMG_EXTS = (".jpg", ".jpeg", ".png")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Train PPE detector")
    p.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    p.add_argument("--model", type=str, default="yolov8s",
                   help="yolov8n | yolov8s | yolov8m (suffix .pt optional)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--device", type=str, default="0" if torch.cuda.is_available() else "cpu")
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--optimizer", type=str, default="AdamW")
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--resume", action="store_true",
                   help="Resume from <project>/<name>/weights/last.pt")
    p.add_argument("--freeze-backbone", action="store_true",
                   help="Freeze first 10 layers (backbone) for small datasets")
    p.add_argument("--oversample-min", type=int, default=0,
                   help="Duplicate images of classes with fewer than N images (0=off)")
    p.add_argument("--project", type=str, default="runs/detect")
    p.add_argument("--name", type=str, default="train")
    return p.parse_args()


def normalize_model_name(name: str) -> str:
    """Accept 'yolov8s' or 'yolov8s.pt' and return the .pt form."""
    name = name if name.endswith(".pt") else f"{name}.pt"
    if name not in VALID_MODELS:
        raise SystemExit(f"Model tidak valid: {name}. Pilih salah satu dari {sorted(VALID_MODELS)}")
    return name


def check_device(device: str) -> None:
    """Fail early with a clear message if a CUDA device is requested but unavailable."""
    if device != "cpu" and not torch.cuda.is_available():
        raise SystemExit(
            f"--device {device} diminta, tetapi CUDA tidak tersedia "
            f"(torch {torch.__version__}). Pakai --device cpu atau pasang torch versi CUDA."
        )


def check_label_ids(data_yaml: Path) -> None:
    """Abort if any label uses a class id outside data.yaml names (e.g. un-remapped id 6)."""
    cfg = yaml.safe_load(data_yaml.read_text())
    nc = len(cfg["names"])
    root = Path(cfg["path"])
    bad: dict[int, int] = {}
    for split in ("train", "val"):
        if split not in cfg:
            continue
        lbl_dir = root / Path(cfg[split]).parent / "labels"
        for lbl in lbl_dir.rglob("*.txt"):
            for line in lbl.read_text().splitlines():
                if line.strip():
                    cid = int(line.split()[0])
                    if cid >= nc:
                        bad[cid] = bad.get(cid, 0) + 1
    if bad:
        raise SystemExit(
            f"Label memakai class id di luar jumlah kelas data.yaml (nc={nc}): {bad}. "
            "Jalankan remap_labels.py atau perbaiki data.yaml."
        )
    logger.info("Cek label OK: semua class id < %d", nc)


def oversample_rare_classes(data_yaml: Path, min_count: int) -> None:
    """Duplicate train images that contain rare classes (fewer than min_count images).

    Duplicates go to train/images/_oversample with labels in train/labels/_oversample,
    which is where Ultralytics looks for them (it swaps /images/ for /labels/ in the path).
    The folder is wiped on every call, so repeated runs do not accumulate copies.
    """
    cfg = yaml.safe_load(data_yaml.read_text())
    train_img_dir = Path(cfg["path"]) / cfg["train"]
    train_lbl_dir = train_img_dir.parent / "labels"

    dup_img_dir = train_img_dir / "_oversample"
    dup_lbl_dir = train_lbl_dir / "_oversample"
    for d in (dup_img_dir, dup_lbl_dir):
        shutil.rmtree(d, ignore_errors=True)
        d.mkdir(parents=True, exist_ok=True)

    img_by_class: dict[int, list[Path]] = {}
    for lbl in train_lbl_dir.glob("*.txt"):
        classes = {int(line.split()[0]) for line in lbl.read_text().splitlines() if line.strip()}
        for c in classes:
            img_by_class.setdefault(c, []).append(lbl)

    n_dup = 0
    for c, lbls in sorted(img_by_class.items()):
        missing = min_count - len(lbls)
        if missing <= 0:
            continue
        for lbl in itertools.islice(itertools.cycle(lbls), missing):
            src_img = next(
                (train_img_dir / f"{lbl.stem}{e}" for e in IMG_EXTS
                 if (train_img_dir / f"{lbl.stem}{e}").exists()),
                None,
            )
            if src_img is None:
                continue
            stem = f"{lbl.stem}_dup{n_dup}"
            shutil.copy2(src_img, dup_img_dir / f"{stem}{src_img.suffix}")
            shutil.copy2(lbl, dup_lbl_dir / f"{stem}.txt")
            n_dup += 1
    logger.info("Oversampling: %d gambar diduplikasi ke %s", n_dup, dup_img_dir)


def main() -> None:
    args = parse_args()
    torch.manual_seed(SEED)
    check_device(args.device)
    logger.info("PyTorch %s | CUDA available: %s", torch.__version__, torch.cuda.is_available())
    logger.info("Library versions: %s",
                json.dumps({"torch": torch.__version__, "ultralytics": ultralytics.__version__}))

    if args.resume:
        last = Path(args.project) / args.name / "weights" / "last.pt"
        if not last.exists():
            raise SystemExit(f"last.pt tidak ditemukan: {last}")
        logger.info("Resume dari %s", last)
        model = YOLO(str(last))
        results = model.train(resume=True)
    else:
        check_label_ids(args.data)
        if args.oversample_min > 0:
            oversample_rare_classes(args.data, args.oversample_min)

        model = YOLO(normalize_model_name(args.model))
        train_args: dict = dict(
            data=str(args.data),
            epochs=args.epochs,
            imgsz=args.imgsz,
            batch=args.batch,
            device=args.device,
            patience=args.patience,
            optimizer=args.optimizer,
            cos_lr=True,
            pretrained=True,
            workers=args.workers,
            seed=SEED,
            plots=True,
            project=args.project,
            name=args.name,
        )
        if args.freeze_backbone:
            train_args["freeze"] = 10  # freeze backbone layers 0-9
            logger.info("Backbone dibekukan (10 layer pertama), mode transfer learning")

        logger.info("Train args: %s", json.dumps({k: str(v) for k, v in train_args.items()}))
        results = model.train(**train_args)

    best = Path(model.trainer.best)
    logger.info("Training selesai. best.pt: %s", best)
    logger.info("mAP50 val: %.4f | mAP50-95 val: %.4f",
                results.results_dict.get("metrics/mAP50(B)", float("nan")),
                results.results_dict.get("metrics/mAP50-95(B)", float("nan")))


if __name__ == "__main__":
    main()