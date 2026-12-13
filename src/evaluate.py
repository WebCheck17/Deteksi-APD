"""Evaluate the trained model: per-class metrics + custom confusion matrix
and error analysis (top false positives / false negatives).

Usage:
    python src/evaluate.py --weights runs/detect/train/weights/best.pt
"""
from __future__ import annotations

import argparse
import json
import logging
from collections import Counter
from pathlib import Path

import yaml
from ultralytics import YOLO

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate PPE detector")
    p.add_argument("--weights", type=Path, required=True)
    p.add_argument("--data", type=Path, default=Path("configs/data.yaml"))
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.6)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--out", type=Path, default=Path("runs/evaluate"))
    return p.parse_args()


def bbox_iou(a: list[float], b: list[float]) -> float:
    """IoU of two xyxy boxes."""
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def per_class_report(metrics, names: dict[int, str]) -> list[dict]:
    """Build per-class P/R/mAP table from ultralytics DetMetrics."""
    p = metrics.box.p      # per-class precision
    r = metrics.box.r      # per-class recall
    ap50 = metrics.box.ap50
    ap = metrics.box.ap
    rows = []
    for i in sorted(names):
        rows.append({
            "class": names[i],
            "precision": round(float(p[i]), 4),
            "recall": round(float(r[i]), 4),
            "mAP50": round(float(ap50[i]), 4),
            "mAP50-95": round(float(ap[i]), 4),
        })
    return rows


def compute_confusion(model: YOLO, data_yaml: Path, imgsz: int,
                      conf: float, iou_thr: float) -> dict:
    """Custom confusion matrix over the val split (IoU-matched, conf-filtered)."""
    cfg = yaml.safe_load(data_yaml.read_text())
    val_img_dir = Path(cfg["path"]) / cfg["val"]
    val_lbl_dir = val_img_dir.parent.parent / "val" / "labels"
    nc = int(cfg["nc"])
    names = {int(k): v for k, v in cfg["names"].items()}

    confusion: Counter = Counter()   # (gt_cls, pred_cls) ; pred_cls=-1 -> FN, gt_cls=-1 -> FP
    img_exts = {".jpg", ".jpeg", ".png"}
    for img_path in sorted(val_img_dir.iterdir()):
        if img_path.suffix.lower() not in img_exts:
            continue
        lbl_path = val_lbl_dir / f"{img_path.stem}.txt"
        gts: list[tuple[int, list[float]]] = []
        if lbl_path.exists():
            for line in lbl_path.read_text().splitlines():
                if not line.strip():
                    continue
                c, xc, yc, w, h = line.split()
                # convert normalized xywh -> xyxy (pixel coords unknown; use normalized)
                xc, yc, w, h = float(xc), float(yc), float(w), float(h)
                gts.append((int(c), [xc - w/2, yc - h/2, xc + w/2, yc + h/2]))

        preds = model.predict(str(img_path), imgsz=imgsz, conf=conf, verbose=False)[0]
        pred_boxes: list[tuple[int, float, list[float]]] = []
        if preds.boxes is not None:
            for b in preds.boxes:
                x1, y1, x2, y2 = b.xyxy[0].tolist()
                # normalize by image size
                pred_boxes.append((int(b.cls[0]), float(b.conf[0]),
                                   [x1/preds.orig_shape[1], y1/preds.orig_shape[0],
                                    x2/preds.orig_shape[1], y2/preds.orig_shape[0]]))

        matched_gt: set[int] = set()
        for pcls, pconf, pb in sorted(pred_boxes, key=lambda x: -x[1]):
            best_iou, best_gt = 0.0, -1
            for gi, (gcls, gb) in enumerate(gts):
                if gi in matched_gt:
                    continue
                iou = bbox_iou(pb, gb)
                if iou > best_iou:
                    best_iou, best_gt = iou, gi
            if best_iou >= iou_thr and best_gt >= 0:
                matched_gt.add(best_gt)
                confusion[(gts[best_gt][0], pcls)] += 1
            else:
                confusion[(-1, pcls)] += 1   # false positive
        for gi, (gcls, _) in enumerate(gts):
            if gi not in matched_gt:
                confusion[(gcls, -1)] += 1   # false negative

    fp_by_class = Counter({names[c]: n for (g, c), n in confusion.items() if g == -1})
    fn_by_class = Counter({names[g]: n for (g, c), n in confusion.items() if c == -1})
    return {
        "confusion_pairs": {f"{names.get(g,'FP')}->{names.get(c,'FN')}": n
                            for (g, c), n in confusion.most_common()},
        "top_false_positives": fp_by_class.most_common(),
        "top_false_negatives": fn_by_class.most_common(),
    }


def main() -> None:
    args = parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    cfg = yaml.safe_load(args.data.read_text())
    names = {int(k): v for k, v in cfg["names"].items()}
    model = YOLO(str(args.weights))

    logger.info("Menjalankan validasi bawaan ultralytics...")
    metrics = model.val(data=str(args.data), imgsz=args.imgsz, conf=args.conf,
                        iou=args.iou, device=args.device, plots=True,
                        project=str(args.out), name="val")

    report = {
        "overall": {
            "mAP50": round(float(metrics.box.map50), 4),
            "mAP50-95": round(float(metrics.box.map), 4),
            "precision": round(float(metrics.box.mp), 4),
            "recall": round(float(metrics.box.mr), 4),
        },
        "per_class": per_class_report(metrics, names),
    }
    logger.info("Overall: %s", json.dumps(report["overall"]))

    # Target checks
    by_name = {r["class"]: r for r in report["per_class"]}
    targets_ok = report["overall"]["mAP50"] >= 0.85
    for crit in ("no_helmet", "no_mask"):
        if crit in by_name and by_name[crit]["recall"] < 0.85:
            targets_ok = False
            logger.warning("Recall %s = %.3f < 0.85 (pelanggaran kritis!)",
                           crit, by_name[crit]["recall"])
    logger.info("Target mAP50>=0.85 & recall(no_helmet,no_mask)>=0.85: %s",
                "TERCAPAI" if targets_ok else "BELUM TERCAPAI")

    logger.info("Menghitung confusion matrix kustom...")
    report["error_analysis"] = compute_confusion(
        model, args.data, args.imgsz, args.conf, args.iou)

    out_file = args.out / "evaluation_report.json"
    out_file.write_text(json.dumps(report, indent=2))
    logger.info("Laporan disimpan: %s", out_file)
    logger.info("Kurva PR/F1/confusion matrix bawaan ada di %s/val", args.out)


if __name__ == "__main__":
    main()