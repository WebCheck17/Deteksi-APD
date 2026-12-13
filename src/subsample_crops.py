"""Pick a class-balanced subset of exactly N crops from a crops dataset (e.g. 3.280 in total).

Reads <source>/crops_manifest.csv (written by crop_dataset.py). Inside each split (train/val/test)
the quota is shared equally over the classes; a class that has fewer crops than its share keeps
all of them and the shortfall goes to the other classes. Real crops are only left out: nothing is
duplicated or synthesized, and the inherited train/val/test split is respected (no leakage).
Within a class, crops from different source photos are preferred over several crops of one photo.

Usage:
    python src/subsample_crops.py --source datasets/ppe_v3_crops --out-dir datasets/ppe_v3_crops_3280 --total 3280 --clean
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
import shutil
from collections import defaultdict
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

SPLITS = ("train", "val", "test")


def waterfill(avail: dict[str, int], total: int) -> dict[str, int]:
    """Share `total` equally over classes; classes with fewer items than their share keep all of them."""
    alloc = {c: 0 for c in avail}
    active = sorted(avail, key=lambda c: avail[c])
    remaining = total
    while active:
        share = remaining / len(active)
        if avail[active[0]] <= share:
            c = active.pop(0)
            alloc[c] = avail[c]
            remaining -= avail[c]
        else:
            base, extra = divmod(remaining, len(active))
            for i, c in enumerate(active):          # classes with the most crops get the +1
                alloc[c] = base + (1 if i >= len(active) - extra else 0)
            remaining = 0
            break
    return alloc


def pick_diverse(rows: list[dict], quota: int, rng: random.Random) -> list[dict]:
    """Choose `quota` crops, taking one crop per source photo first, then a second, and so on."""
    by_img: dict[str, list[dict]] = defaultdict(list)
    for r in rows:
        by_img[r["source_image"]].append(r)
    imgs = sorted(by_img)
    rng.shuffle(imgs)
    for k in imgs:
        rng.shuffle(by_img[k])
    chosen, depth = [], 0
    while len(chosen) < quota:
        layer = [by_img[k][depth] for k in imgs if len(by_img[k]) > depth]
        if not layer:
            break
        chosen += layer[: quota - len(chosen)]
        depth += 1
    return chosen


def main() -> None:
    ap = argparse.ArgumentParser(description="Class-balanced subset of exactly N crops")
    ap.add_argument("--source", type=Path, default=Path("datasets/ppe_v3_crops"))
    ap.add_argument("--out-dir", type=Path, default=Path("datasets/ppe_v3_crops_3280"))
    ap.add_argument("--total", type=int, default=3280)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.2, 0.1))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clean", action="store_true")
    args = ap.parse_args()

    if abs(sum(args.ratios) - 1.0) > 1e-6:
        raise SystemExit("--ratios harus berjumlah 1.0")
    with open(args.source / "crops_manifest.csv", newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        raise SystemExit("crops_manifest.csv kosong")
    fields = list(rows[0].keys())
    classes = sorted({r["class"] for r in rows})
    pool: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for r in rows:
        pool[(r["split"], r["class"])].append(r)
    if len(rows) < args.total:
        raise SystemExit(f"Hanya ada {len(rows)} crop, kurang dari --total {args.total}")

    split_total = {s: round(args.total * r) for s, r in zip(SPLITS, args.ratios)}
    split_total["test"] += args.total - sum(split_total.values())
    out = args.out_dir
    if out.exists() and any(out.iterdir()):
        if not args.clean:
            raise SystemExit(f"{out} sudah berisi data. Pakai --clean untuk menimpa.")
        shutil.rmtree(out)
    out.mkdir(parents=True)

    rng = random.Random(args.seed)
    selected: list[dict] = []
    table = {c: {s: 0 for s in SPLITS} for c in classes}
    for s in SPLITS:
        avail = {c: len(pool[(s, c)]) for c in classes}
        if sum(avail.values()) < split_total[s]:
            raise SystemExit(f"Split {s}: tersedia {sum(avail.values())} crop, butuh {split_total[s]}. "
                             "Ubah --ratios atau buat crop lebih banyak (turunkan --min-size).")
        alloc = waterfill(avail, split_total[s])
        for c in classes:
            pick = pick_diverse(pool[(s, c)], alloc[c], rng)
            selected += pick
            table[c][s] = len(pick)

    for r in selected:
        dst = out / r["crop"]
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(args.source / r["crop"], dst)
    with open(out / "crops_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(selected)

    logger.info("%-10s %7s %7s %7s %8s %10s", "kelas", "train", "val", "test", "TOTAL", "tersedia")
    for c in classes:
        tot = sum(table[c].values())
        have = sum(len(pool[(s, c)]) for s in SPLITS)
        logger.info("%-10s %7d %7d %7d %8d %10d", c, table[c]["train"], table[c]["val"], table[c]["test"], tot, have)
    grand = {s: sum(table[c][s] for c in classes) for s in SPLITS}
    logger.info("%-10s %7d %7d %7d %8d", "TOTAL", grand["train"], grand["val"], grand["test"], sum(grand.values()))
    totals = {c: sum(table[c].values()) for c in classes}
    short = [c for c in classes if totals[c] < 0.9 * max(totals.values())]
    if short:
        logger.warning("Kelas di bawah ~90%% kelas terbanyak (crop tersedia terbatas): %s", short)
    (out / "subset_report.json").write_text(json.dumps(
        {"total": len(selected), "seed": args.seed, "ratios": list(args.ratios), "per_class": table,
         "available": {c: {s: len(pool[(s, c)]) for s in SPLITS} for c in classes}}, indent=2))
    logger.info("Selesai: %s (%d crop)", out, len(selected))


if __name__ == "__main__":
    main()