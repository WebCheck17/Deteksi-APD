"""Leakage-safe split for the PPE dataset.

Pools every image of a source folder (Roboflow train/valid/test are merged back, or a flat
images/+labels/ layout), groups copies of the same photo, then splits BY GROUP with class
stratification. Groups matching --train-only-* options are forced into train (e.g. frames
from the same fixed warehouse camera), so val/test measure generalisation to new scenes.

Usage:
    python src/split_dataset.py --source datasets/merged_all \
        --out-dir datasets/ppe_v3 --seed 42 --clean --subsets 0.1 0.25 0.5 \
        --train-only-ref refs/gudang.jpg --ref-dist 10
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import logging
import platform
import random
import re
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import yaml

logging.basicConfig(level=logging.INFO, format="%(asctime)s | %(levelname)s | %(message)s")
logger = logging.getLogger(__name__)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
SPLITS = ("train", "val", "test")


def load_names(data_yaml: Path) -> dict[int, str]:
    """Read class names from data.yaml (dict or list); ids must be 0..n-1."""
    if not data_yaml.exists():
        raise FileNotFoundError(f"data.yaml tidak ditemukan: {data_yaml}")
    raw = yaml.safe_load(data_yaml.read_text(encoding="utf-8"))["names"]
    names = dict(enumerate(raw)) if isinstance(raw, list) else {int(k): str(v) for k, v in raw.items()}
    if sorted(names) != list(range(len(names))):
        raise ValueError(f"ID kelas harus berurutan 0..n-1, dapat {sorted(names)}")
    return names


def parse_label(path: Path, num_classes: int) -> list[int] | None:
    """Return class ids in a YOLO label file, or None if the file is malformed.

    A class id outside 0..num_classes-1 aborts the run (labels not remapped).
    """
    ids: list[int] = []
    for line_no, line in enumerate(path.read_text().splitlines(), start=1):
        parts = line.split()
        if not parts:
            continue
        if len(parts) != 5:
            logger.warning("Label rusak (%s:%d), dilewati", path.name, line_no)
            return None
        cid = int(parts[0])
        if not 0 <= cid < num_classes:
            raise SystemExit(
                f"Class id {cid} di {path} di luar 0..{num_classes - 1}. "
                "Pastikan data.yaml sumber sama dengan label."
            )
        coords = [float(v) for v in parts[1:]]
        if not all(0.0 <= c <= 1.0 for c in coords):
            logger.warning("Koordinat di luar [0,1] (%s:%d), dilewati", path.name, line_no)
            return None
        ids.append(cid)
    return ids


def collect_pairs(source: Path, skip: Path, num_classes: int) -> list[dict]:
    """Find every (image, label) pair under source; works for split or flat layouts."""
    items: list[dict] = []
    seen: set[str] = set()
    skipped = 0
    for img in sorted(source.rglob("*")):
        if img.suffix.lower() not in IMAGE_EXTS or img.parent.name != "images":
            continue
        if skip in img.resolve().parents:
            continue
        lbl = img.parent.parent / "labels" / f"{img.stem}.txt"
        if not lbl.exists():
            skipped += 1
            continue
        if img.name in seen:
            logger.warning("Nama file ganda dilewati: %s", img.name)
            skipped += 1
            continue
        if cv2.imread(str(img)) is None:
            logger.warning("Gambar korup dilewati: %s", img.name)
            skipped += 1
            continue
        ids = parse_label(lbl, num_classes)
        if ids is None:
            skipped += 1
            continue
        seen.add(img.name)
        items.append({"img": img, "lbl": lbl, "cls": Counter(ids)})
    logger.info("Pasangan valid: %d | dilewati: %d", len(items), skipped)
    if not items:
        raise SystemExit("Tidak ada pasangan gambar+label yang valid di --source")
    return items


class UnionFind:
    def __init__(self, n: int) -> None:
        self.p = list(range(n))

    def find(self, a: int) -> int:
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a: int, b: int) -> None:
        ra, rb = self.find(a), self.find(b)
        if ra != rb:
            self.p[rb] = ra


def roboflow_key(stem: str) -> str:
    """'utama_00014_jpg.rf.6719c8...' -> 'utama_00014_jpg' (same source photo)."""
    return re.split(r"\.rf\.", stem)[0]


def dhash_pair(path: Path, size: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Difference hash of an image and of its horizontal mirror."""
    g = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise SystemExit(f"Gambar tidak bisa dibaca: {path}")
    small = cv2.resize(g, (size + 1, size), interpolation=cv2.INTER_AREA)
    flip = small[:, ::-1]
    return (small[:, 1:] > small[:, :-1]).ravel(), (flip[:, 1:] > flip[:, :-1]).ravel()


def build_groups(items: list[dict], hash_dist: int, use_hash: bool) -> tuple[list[list[int]], int]:
    """Cluster images that are the same photo; returns (groups, n_merged_by_hash)."""
    n = len(items)
    uf = UnionFind(n)

    first_by_key: dict[str, int] = {}
    for i, it in enumerate(items):
        key = roboflow_key(it["img"].stem)
        if key in first_by_key:
            uf.union(first_by_key[key], i)
        else:
            first_by_key[key] = i
    by_name = len({uf.find(i) for i in range(n)})

    if use_hash:
        pairs = [dhash_pair(it["img"]) for it in items]
        H = np.stack([p[0] for p in pairs])
        Hf = np.stack([p[1] for p in pairs])
        for i in range(n - 1):
            d = np.minimum((H[i + 1:] != H[i]).sum(1), (H[i + 1:] != Hf[i]).sum(1))
            for j in np.nonzero(d <= hash_dist)[0]:
                uf.union(i, i + 1 + int(j))
    after = len({uf.find(i) for i in range(n)})

    comps: dict[int, list[int]] = defaultdict(list)
    for i in range(n):
        comps[uf.find(i)].append(i)
    logger.info("Gambar: %d | grup (nama): %d | grup (nama+hash): %d", n, by_name, after)
    return list(comps.values()), by_name - after


def find_locked_groups(items: list[dict], groups: list[list[int]], patterns: list[str],
                       list_file: Path | None, refs: list[Path], ref_dist: int
                       ) -> tuple[set[int], dict[int, str]]:
    """Groups that must go to train only.

    Returns (locked group indices, {item index: reason} for direct matches).
    A group is locked as a whole if any of its images matches, so groups never split.
    """
    regexes = [re.compile(p, re.I) for p in patterns]
    listed: set[str] = set()
    if list_file:
        listed = {Path(ln.strip()).stem
                  for ln in list_file.read_text(encoding="utf-8").splitlines() if ln.strip()}
    ref_hashes = [dhash_pair(r)[0] for r in refs]

    hits: dict[int, str] = {}
    for i, it in enumerate(items):
        name, stem = it["img"].name, it["img"].stem
        if any(rx.search(name) for rx in regexes):
            hits[i] = "pattern"
        elif stem in listed:
            hits[i] = "list"
        elif ref_hashes:
            h = dhash_pair(it["img"])[0]
            if any(int((h != r).sum()) <= ref_dist for r in ref_hashes):
                hits[i] = "ref"

    item_group = {i: gi for gi, g in enumerate(groups) for i in g}
    locked = {item_group[i] for i in hits}
    n_imgs = sum(len(groups[k]) for k in locked)
    logger.info("Dikunci ke train: %d grup / %d gambar (%d cocok langsung)",
                len(locked), n_imgs, len(hits))
    if len(locked) == len(groups):
        raise SystemExit("Semua grup terkunci ke train; periksa pola/referensi/--ref-dist.")
    return locked, hits


def stratified_group_split(groups: list[list[int]], items: list[dict],
                           ratios: tuple[float, float, float], seed: int,
                           locked: set[int] | frozenset = frozenset()) -> dict[str, list[int]]:
    """Greedy assignment of whole groups so class instance ratios track the targets.

    Groups in `locked` go straight to train and count toward its quota, so the remaining
    groups are steered to val/test to keep class ratios balanced.
    """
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
    target = {s: {k: r * v for k, v in total.items()} for s, r in zip(SPLITS, ratios)}
    cur = {s: Counter() for s in SPLITS}

    out: dict[str, list[int]] = {s: [] for s in SPLITS}
    for k in sorted(locked):
        cur["train"].update(stats[k])
        out["train"].extend(groups[k])

    order = [k for k in range(len(groups)) if k not in locked]
    rng.shuffle(order)
    order.sort(key=lambda k: -sum(stats[k].values()))  # big groups first, ties stay shuffled

    for k in order:
        best, best_score = None, -1e18
        for s in SPLITS:
            score = sum(v * (target[s][c] - cur[s][c]) / max(target[s][c], 1.0)
                        for c, v in stats[k].items())
            score += rng.random() * 1e-9
            if score > best_score:
                best, best_score = s, score
        cur[best].update(stats[k])
        out[best].extend(groups[k])
    return out


def write_split(items: list[dict], assignment: dict[str, list[int]], out_dir: Path) -> None:
    for s, idxs in assignment.items():
        (out_dir / s / "images").mkdir(parents=True, exist_ok=True)
        (out_dir / s / "labels").mkdir(parents=True, exist_ok=True)
        for i in idxs:
            it = items[i]
            shutil.copy2(it["img"], out_dir / s / "images" / it["img"].name)
            shutil.copy2(it["lbl"], out_dir / s / "labels" / it["lbl"].name)


def write_yaml(path: Path, out_dir: Path, train: str, names: dict[int, str]) -> None:
    cfg = {"path": out_dir.resolve().as_posix(), "train": train,
           "val": "val/images", "test": "test/images", "names": names}
    path.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")


def write_subsets(items: list[dict], groups_in_train: list[list[int]], fractions: list[float],
                  out_dir: Path, names: dict[int, str], seed: int) -> None:
    """Nested labeled-data subsets (10% inside 25% inside 50%) for the learning curve."""
    rng = random.Random(seed + 1)
    order = groups_in_train[:]
    rng.shuffle(order)
    n_train = sum(len(g) for g in order)
    for frac in sorted(fractions):
        chosen, count = [], 0
        for g in order:
            if count >= frac * n_train:
                break
            chosen.append(g)
            count += len(g)
        paths = [(out_dir / "train" / "images" / items[i]["img"].name).resolve().as_posix()
                 for g in chosen for i in g]
        tag = f"p{int(round(frac * 100))}"
        (out_dir / f"train_{tag}.txt").write_text("\n".join(sorted(paths)) + "\n")
        write_yaml(out_dir / f"data_{tag}.yaml", out_dir, f"train_{tag}.txt", names)
        logger.info("Subset %s: %d gambar", tag, len(paths))


def distribution(items: list[dict], idxs: list[int], names: dict[int, str]) -> dict[str, int]:
    c: Counter = Counter()
    for i in idxs:
        c.update(items[i]["cls"])
    return {names[k]: c.get(k, 0) for k in sorted(names)}


def library_versions() -> dict[str, str]:
    v = {"python": platform.python_version(), "opencv": cv2.__version__,
         "numpy": np.__version__, "pyyaml": yaml.__version__}
    try:
        import ultralytics
        v["ultralytics"] = ultralytics.__version__
    except ImportError:
        pass
    return v


def main() -> None:
    ap = argparse.ArgumentParser(description="Leakage-safe stratified group split")
    ap.add_argument("--source", type=Path, required=True,
                    help="Roboflow export (train/valid/test) or flat images/+labels/")
    ap.add_argument("--data-yaml", type=Path, default=None, help="default: <source>/data.yaml")
    ap.add_argument("--out-dir", type=Path, default=Path("datasets/ppe_v3"))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--ratios", type=float, nargs=3, default=(0.7, 0.15, 0.15))
    ap.add_argument("--hash-dist", type=int, default=3,
                    help="Max Hamming distance (of 64 bits) to treat two images as the same photo")
    ap.add_argument("--no-hash", action="store_true", help="Group by file name only")
    ap.add_argument("--subsets", type=float, nargs="*", default=[],
                    help="Fractions of train for the learning curve, e.g. 0.1 0.25 0.5")
    ap.add_argument("--train-only-pattern", nargs="*", default=[],
                    help="Regex on file name; matching images (and their groups) go to train only")
    ap.add_argument("--train-only-list", type=Path, default=None,
                    help="Text file with image names/stems to force into train")
    ap.add_argument("--train-only-ref", type=Path, nargs="*", default=[],
                    help="Reference images; anything similar (dhash) is forced into train")
    ap.add_argument("--ref-dist", type=int, default=10,
                    help="Max Hamming distance (of 64 bits) to a reference image")
    ap.add_argument("--clean", action="store_true", help="Delete --out-dir first if it exists")
    args = ap.parse_args()

    if abs(sum(args.ratios) - 1.0) > 1e-6:
        raise SystemExit("--ratios harus berjumlah 1.0")
    names = load_names(args.data_yaml or args.source / "data.yaml")
    logger.info("Kelas (%d): %s", len(names), names)

    out_dir = args.out_dir
    if out_dir.exists() and any(out_dir.iterdir()):
        if not args.clean:
            raise SystemExit(f"{out_dir} sudah berisi data. Pakai --clean untuk menimpa.")
        shutil.rmtree(out_dir)

    items = collect_pairs(args.source, out_dir.resolve(), len(names))
    groups, merged = build_groups(items, args.hash_dist, not args.no_hash)

    locked, hits = find_locked_groups(items, groups, args.train_only_pattern,
                                      args.train_only_list, args.train_only_ref, args.ref_dist)
    assignment = stratified_group_split(groups, items, tuple(args.ratios), args.seed, locked)

    group_split: dict[int, str] = {}
    for s, idxs in assignment.items():
        for i in idxs:
            group_split[i] = s
    for g in groups:
        assert len({group_split[i] for i in g}) == 1, "Satu grup terpecah ke beberapa split"
    for i in hits:
        assert group_split[i] == "train", "Gambar terkunci ada di luar train"

    write_split(items, assignment, out_dir)
    write_yaml(out_dir / "data.yaml", out_dir, "train/images", names)

    train_groups = [g for g in groups if group_split[g[0]] == "train"]
    if args.subsets:
        write_subsets(items, train_groups, args.subsets, out_dir, names, args.seed)

    with open(out_dir / "split_manifest.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["image", "group_root", "split", "locked"])
        locked_imgs = {i for k in locked for i in groups[k]}
        for i, it in enumerate(items):
            w.writerow([it["img"].name, roboflow_key(it["img"].stem), group_split[i],
                        int(i in locked_imgs)])

    if hits:
        with open(out_dir / "locked_train.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            w.writerow(["image", "reason"])
            for i, why in sorted(hits.items()):
                w.writerow([items[i]["img"].name, why])

    dist = {s: distribution(items, idxs, names) for s, idxs in assignment.items()}
    locked_dist = distribution(items, sorted(locked_imgs), names) if locked else {}
    manifest = {
        "seed": args.seed, "ratios": list(args.ratios), "hash_dist": args.hash_dist,
        "source": str(args.source), "classes": names,
        "images_per_split": {s: len(v) for s, v in assignment.items()},
        "instances_per_split": dist, "groups": len(groups), "groups_merged_by_hash": merged,
        "locked_train_groups": len(locked), "locked_train_images": len(locked_imgs),
        "locked_train_matches": len(hits), "locked_instances": locked_dist,
        "train_only_pattern": args.train_only_pattern,
        "train_only_ref": [str(r) for r in args.train_only_ref], "ref_dist": args.ref_dist,
        "versions": library_versions(),
        "file_list_sha256": hashlib.sha256(
            "\n".join(sorted(it["img"].name for it in items)).encode()).hexdigest(),
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False))

    logger.info("=== Gambar per split: %s", manifest["images_per_split"])
    for cname in names.values():
        tot = sum(dist[s][cname] for s in SPLITS) or 1
        row = " | ".join(f"{s} {dist[s][cname]:>5} ({100 * dist[s][cname] / tot:4.1f}%)" for s in SPLITS)
        logger.info("%-10s %s", cname, row)
    if locked:
        logger.info("=== Porsi anotasi terkunci di train, per kelas:")
        for cname in names.values():
            tr = dist["train"][cname] or 1
            lk = locked_dist.get(cname, 0)
            logger.info("%-10s %5d dari %5d anotasi train (%4.1f%%)", cname, lk, dist["train"][cname],
                        100 * lk / tr)
    logger.info("Selesai: %s (train dengan %s)", out_dir, (out_dir / "data.yaml").as_posix())


if __name__ == "__main__":
    main()