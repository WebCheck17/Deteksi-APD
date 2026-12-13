"""Leakage-safe stratified GROUP k-fold on top of an existing split (train+val pooled, test untouched).

Reads datasets/ppe_v3 (made by split_dataset.py), keeps its test/ folder as a fixed hold-out,
pools train+val, regroups copies of the same photo (file-name key + dhash, same rules as
split_dataset.py) and assigns whole groups to K folds so class instances stay balanced.

No images are copied. For every fold it writes, in the dataset root:
    cv_train_f{i}.txt, cv_val_f{i}.txt   image lists with "./<split>/images/<name>" paths
                                         (Ultralytics expands "./" to the txt's own folder,
                                          so the files work on Windows and Colab unchanged)
    data_cv_f{i}.yaml                    train/val = this fold's lists, test = test/images
    cv_manifest.csv / cv_manifest.json   fold of every image + per-fold statistics

Usage:
    python src/make_kfold.py --source datasets/ppe_v3 --k 5 --seed 42
"""
from __future__ import annotations

import argparse
import csv
import json
import logging
import random
from collections import Counter
from pathlib import Path

import yaml

from split_dataset import build_groups, collect_pairs, load_names

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)


def stratified_group_kfold(groups: list[list[int]], items: list[dict], k: int, seed: int) -> list[list[int]]:
    """Greedy assignment of whole groups to k folds so class instance counts track total/k."""
    rng = random.Random(seed)
    stats = []
    for g in groups:
        c: Counter = Counter()
        for i in g:
            c.update(items[i]["cls"])
        c["__img__"] = len(g)
        stats.append(c)
    total: Counter = Counter()
    for c in stats:
        total.update(c)
    target = [{key: v / k for key, v in total.items()} for _ in range(k)]
    cur = [Counter() for _ in range(k)]

    order = list(range(len(groups)))
    rng.shuffle(order)
    order.sort(key=lambda j: -sum(stats[j].values()))  # big groups first, ties stay shuffled

    folds: list[list[int]] = [[] for _ in range(k)]
    for j in order:
        best, best_score = 0, -1e18
        for f in range(k):
            score = sum(v * (target[f][c] - cur[f][c]) / max(target[f][c], 1.0) for c, v in stats[j].items())
            score += rng.random() * 1e-9
            if score > best_score:
                best, best_score = f, score
        cur[best].update(stats[j])
        folds[best].extend(groups[j])
    return folds


def main() -> None:
    ap = argparse.ArgumentParser(description="Stratified group k-fold (test set stays fixed)")
    ap.add_argument("--source", type=Path, default=Path("datasets/ppe_v3"))
    ap.add_argument("--k", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--hash-dist", type=int, default=3)
    ap.add_argument("--no-hash", action="store_true")
    args = ap.parse_args()

    src = args.source
    names = load_names(src / "data.yaml")
    items_all = collect_pairs(src, src / "__none__", len(names))
    items = [it for it in items_all if it["img"].parent.parent.name != "test"]
    n_test = len(items_all) - len(items)
    if not items or n_test == 0:
        raise SystemExit("Butuh folder train/val DAN test di --source (hasil split_dataset.py).")
    logger.info("Pool CV (train+val): %d gambar | test tetap: %d gambar", len(items), n_test)

    groups, _ = build_groups(items, args.hash_dist, not args.no_hash)
    folds = stratified_group_kfold(groups, items, args.k, args.seed)

    fold_of: dict[int, int] = {}
    for f, idxs in enumerate(folds):
        for i in idxs:
            fold_of[i] = f
    assert len(fold_of) == len(items), "Ada gambar yang tidak masuk fold"
    for g in groups:
        assert len({fold_of[i] for i in g}) == 1, "Satu grup terpecah ke beberapa fold"

    rel = lambda it: f"./{it['img'].parent.parent.name}/images/{it['img'].name}"
    for f in range(args.k):
        val = sorted(rel(items[i]) for i in folds[f])
        train = sorted(rel(items[i]) for i in range(len(items)) if fold_of[i] != f)
        assert not set(val) & set(train)
        (src / f"cv_val_f{f}.txt").write_text("\n".join(val) + "\n")
        (src / f"cv_train_f{f}.txt").write_text("\n".join(train) + "\n")
        cfg = {"train": f"cv_train_f{f}.txt", "val": f"cv_val_f{f}.txt", "test": "test/images", "names": names}
        (src / f"data_cv_f{f}.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True),
                                                encoding="utf-8")

    with open(src / "cv_manifest.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["image", "origin_split", "fold"])
        for i, it in enumerate(items):
            w.writerow([it["img"].name, it["img"].parent.parent.name, fold_of[i]])

    per_fold = []
    for f in range(args.k):
        c: Counter = Counter()
        for i in folds[f]:
            c.update(items[i]["cls"])
        per_fold.append({"images": len(folds[f]), **{names[k]: c.get(k, 0) for k in sorted(names)}})
    manifest = {"k": args.k, "seed": args.seed, "hash_dist": args.hash_dist, "pool_images": len(items),
                "test_images": n_test, "groups": len(groups), "per_fold_val": per_fold}
    (src / "cv_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    logger.info("=== Isi tiap fold validasi (gambar | anotasi per kelas) ===")
    header = " ".join(f"{n:>9}" for n in names.values())
    logger.info("fold  gambar %s", header)
    for f, row in enumerate(per_fold):
        logger.info("%4d %7d %s", f, row["images"], " ".join(f"{row[n]:>9}" for n in names.values()))
    logger.info("Selesai. File cv_*.txt dan data_cv_f*.yaml ada di %s", src)


if __name__ == "__main__":
    main()
