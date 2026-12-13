"""Ringkas hasil K-fold (runs_cv) untuk jurnal: tabel rata-rata ± sd, CI 95%, per kelas, kurva, konfigurasi.

Pemakaian:
    python src/summarize_cv.py --runs runs_cv --out runs/journal --comma

Membaca per fold: metrics.json (val + test), per_class.json (opsional), results.csv, args.yaml.
Nilai ditampilkan dalam persen. Dependensi: numpy, pyyaml; matplotlib (opsional, untuk gambar).
"""
from __future__ import annotations

import argparse
import csv
import itertools
import json
import math
import re
from pathlib import Path

import numpy as np
import yaml

KEYS = ["P", "R", "F1", "mAP50", "mAP5095"]
NAME = {"P": "Precision", "R": "Recall", "F1": "F1-score", "mAP50": "mAP@0,5", "mAP5095": "mAP@0,5:0,95",
        "AP50": "AP@0,5", "AP5095": "AP@0,5:0,95"}
T975 = {1: 12.706, 2: 4.303, 3: 3.182, 4: 2.776, 5: 2.571, 6: 2.447, 7: 2.365, 8: 2.306, 9: 2.262, 10: 2.228,
        11: 2.201, 12: 2.179, 13: 2.160, 14: 2.145, 15: 2.131, 16: 2.120, 17: 2.110, 18: 2.101, 19: 2.093, 20: 2.086}
CONFIG_KEYS = ["model", "epochs", "patience", "batch", "imgsz", "optimizer", "lr0", "lrf", "cos_lr", "seed",
               "deterministic", "cache", "workers", "freeze", "close_mosaic", "mosaic", "mixup", "hsv_h", "hsv_s",
               "hsv_v", "fliplr", "scale", "translate", "weight_decay", "momentum", "warmup_epochs"]
COMMA = False


def f1(x: float, nd: int = 1) -> str:
    s = f"{x:.{nd}f}"
    return s.replace(".", ",") if COMMA else s


def t_crit(df: int) -> float:
    return T975.get(df, 2.0 if df <= 30 else 1.96)


def stats(vals) -> dict:
    a = np.asarray(vals, dtype=float)
    n = len(a)
    sd = float(a.std(ddof=1)) if n > 1 else float("nan")
    ci = t_crit(n - 1) * sd / math.sqrt(n) if n > 1 else float("nan")
    m = float(a.mean())
    return {"n": n, "mean": m, "sd": sd, "lo": m - ci, "hi": m + ci}


def pm(s: dict) -> str:
    return f"{f1(s['mean'])} ± {f1(s['sd'])}" if s["n"] > 1 else f"{f1(s['mean'])}"


def load_runs(root: Path) -> dict[str, dict[int, Path]]:
    """Find cv_<tag>_f<k> folders at any depth under root (handles zips that unpack one level deeper)."""
    runs: dict[str, dict[int, Path]] = {}
    for d in sorted(root.rglob("cv_*_f*")):
        m = re.match(r"cv_(.+)_f(\d+)$", d.name)
        if m and d.is_dir():
            tag, k = m.group(1), int(m.group(2))
            if k in runs.get(tag, {}):
                print(f"PERINGATAN: folder ganda untuk {tag} fold {k}, dipakai yang pertama: {runs[tag][k]}")
                continue
            runs.setdefault(tag, {})[k] = d
    return runs


def read_json(p: Path):
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def per_class_of(folder: Path, metrics: dict | None) -> dict | None:
    """Per-class metrics for one fold: per_class.json, else the val_per/test_per lists inside metrics.json."""
    pcj = read_json(folder / "per_class.json")
    if pcj:
        out = pcj
    elif metrics and ("val_per" in metrics or "test_per" in metrics):
        out = {}
        for split in ("val", "test"):
            rows = metrics.get(f"{split}_per")
            if rows:
                out[split] = {r["kelas"]: {k: r[k] for k in ("P", "R", "AP50", "AP5095")} for r in rows}
    else:
        return None
    for split in out.values():          # F1 per class, computed the same way as for the overall metrics
        for v in split.values():
            if "F1" not in v:
                v["F1"] = 2 * v["P"] * v["R"] / (v["P"] + v["R"] + 1e-9)
    return out


def write_csv(path: Path, header: list, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def read_results(p: Path) -> dict[str, np.ndarray]:
    rows = list(csv.reader(open(p, encoding="utf-8")))
    head = [h.strip() for h in rows[0]]
    cols = {h: [] for h in head}
    for r in rows[1:]:
        for h, v in zip(head, r):
            try:
                cols[h].append(float(v))
            except ValueError:
                cols[h].append(float("nan"))
    return {h: np.array(v) for h, v in cols.items()}


def wilcoxon_exact(d: np.ndarray) -> tuple[float, float]:
    """Two-sided exact Wilcoxon signed-rank p-value and the smallest attainable p for this n."""
    d = d[d != 0]
    n = len(d)
    if n == 0:
        return float("nan"), float("nan")
    absd = np.abs(d)
    order = absd.argsort()
    ranks = np.empty(n)
    i = 0
    while i < n:                      # average ranks for ties
        j = i
        while j + 1 < n and absd[order[j + 1]] == absd[order[i]]:
            j += 1
        ranks[order[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    w_obs = ranks[d > 0].sum()
    mu = ranks.sum() / 2
    ext = sum(1 for sg in itertools.product([0, 1], repeat=n)
              if abs(np.dot(sg, ranks) - mu) >= abs(w_obs - mu) - 1e-9)
    return ext / 2 ** n, 2 / 2 ** n


def main() -> None:
    global COMMA
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", type=Path, default=Path("runs_cv"))
    ap.add_argument("--out", type=Path, default=Path("runs/journal"))
    ap.add_argument("--comma", action="store_true", help="Desimal koma (85,2) gaya naskah Indonesia")
    a = ap.parse_args()
    COMMA = a.comma
    runs = load_runs(a.runs)
    if not runs:
        found = [str(p) for p in sorted(a.runs.iterdir())[:10]] if a.runs.is_dir() else []
        raise SystemExit(
            f"Tidak ada folder cv_<tag>_f<k> di {a.runs.resolve()}\n"
            f"Folder ada: {a.runs.is_dir()} | isi tingkat pertama: {found}\n"
            "Cek dengan: Get-ChildItem -Recurse -Directory -Filter 'cv_*' | Select-Object FullName")
    a.out.mkdir(parents=True, exist_ok=True)
    per_tag_folds: dict[str, dict[int, dict]] = {}

    for tag, folds in runs.items():
        print("=" * 78)
        print(f"MODEL: {tag} | fold ditemukan: {sorted(folds)}")
        done = {f: read_json(d / "metrics.json") for f, d in folds.items() if (d / "metrics.json").exists()}
        miss = sorted(set(folds) - set(done))
        if miss:
            print(f"PERINGATAN: fold tanpa metrics.json (diabaikan): {miss}. Jalankan sel lanjut-training dulu.")
        if not done:
            continue
        per_tag_folds[tag] = done
        fids = sorted(done)

        # ---- overall table: validation folds and hold-out test
        rows_csv = []
        for split, title in (("val", "Fold validasi (cross-validation)"), ("test", "Test hold-out")):
            print(f"\n{title}  | n fold = {len(fids)}")
            print(f"{'Metrik':<16}{'rata-rata ± sd':>18}{'CI 95%':>22}")
            for k in KEYS:
                s = stats([100 * done[f][split][k] for f in fids])
                ci = f"[{f1(s['lo'])}; {f1(s['hi'])}]" if s["n"] > 1 else "-"
                print(f"{NAME[k]:<16}{pm(s):>18}{ci:>22}")
                rows_csv.append([split, NAME[k], f"{s['mean']:.2f}", f"{s['sd']:.2f}", f"{s['lo']:.2f}",
                                 f"{s['hi']:.2f}", s["n"]] + [f"{100 * done[f][split][k]:.2f}" for f in fids])
        write_csv(a.out / f"ringkasan_{tag}.csv",
                  ["split", "metrik", "mean", "sd", "ci95_low", "ci95_high", "n"] + [f"fold{f}" for f in fids],
                  rows_csv)

        # ---- per class
        pc = {f: per_class_of(folds[f], done[f]) for f in fids}
        pc = {f: v for f, v in pc.items() if v}
        if pc:
            for split in ("test", "val"):
                classes = sorted({c for v in pc.values() for c in v.get(split, {})})
                if not classes:
                    continue
                print(f"\nPer kelas ({'test hold-out' if split == 'test' else 'fold validasi'}), "
                      f"n fold = {len(pc)}")
                print(f"{'Kelas':<12}" + "".join(f"{NAME[k]:>17}" for k in ("P", "R", "F1", "AP50", "AP5095")))
                out_rows, ap_means = [], {}
                for c in classes:
                    row, cells = [c], []
                    for k in ("P", "R", "F1", "AP50", "AP5095"):
                        vals = [100 * v[split][c][k] for v in pc.values() if c in v.get(split, {})]
                        s = stats(vals) if vals else None
                        cells.append(pm(s) if s else "-")
                        row += [f"{s['mean']:.2f}", f"{s['sd']:.2f}"] if s else ["", ""]
                        if k == "AP50" and s:
                            ap_means[c] = s["mean"]
                    out_rows.append(row)
                    print(f"{c:<12}" + "".join(f"{x:>17}" for x in cells))
                if ap_means:
                    worst = min(ap_means, key=ap_means.get)
                    print(f"Kelas paling sulit (AP@0,5 terendah): {worst} ({f1(ap_means[worst])})")
                write_csv(a.out / f"per_kelas_{tag}_{split}.csv",
                          ["kelas", "P_mean", "P_sd", "R_mean", "R_sd", "F1_mean", "F1_sd", "AP50_mean", "AP50_sd",
                           "AP5095_mean", "AP5095_sd"], out_rows)
        else:
            print("\n(metrik per kelas tidak ditemukan: tidak ada per_class.json dan metrics.json tanpa val_per/test_per)")

        # ---- config (reproducibility)
        args0 = yaml.safe_load(open(folds[fids[0]] / "args.yaml")) if (folds[fids[0]] / "args.yaml").exists() else {}
        cfg_rows = [[k, args0[k]] for k in CONFIG_KEYS if k in args0]
        seeds = sorted({(yaml.safe_load(open(folds[f] / "args.yaml")) or {}).get("seed")
                        for f in fids if (folds[f] / "args.yaml").exists()}, key=str)
        if cfg_rows:
            print("\nKonfigurasi training (args.yaml, fold pertama):")
            print("  " + ", ".join(f"{k}={v}" for k, v in cfg_rows))
            print(f"  seed per fold: {seeds}")
            write_csv(a.out / f"konfigurasi_{tag}.csv", ["parameter", "nilai"], cfg_rows)

        # ---- learning curves
        try:
            import matplotlib
            matplotlib.use("Agg")
            import matplotlib.pyplot as plt
            fig, axes = plt.subplots(1, 2, figsize=(11, 4))
            for ax, col, ttl in ((axes[0], "metrics/mAP50(B)", "mAP@0,5"),
                                 (axes[1], "metrics/mAP50-95(B)", "mAP@0,5:0,95")):
                curves = []
                for f in fids:
                    rp = folds[f] / "results.csv"
                    if rp.exists():
                        r = read_results(rp)
                        if col in r:
                            curves.append(100 * r[col])
                            ax.plot(range(1, len(r[col]) + 1), 100 * r[col], lw=0.8, alpha=0.4, label=f"fold {f}")
                if curves:
                    L = max(len(c) for c in curves)
                    M = np.full((len(curves), L), np.nan)
                    for i, c in enumerate(curves):
                        M[i, :len(c)] = c
                    ax.plot(range(1, L + 1), np.nanmean(M, 0), "k", lw=2, label="rata-rata")
                ax.set_xlabel("Epoch")
                ax.set_ylabel(f"{ttl} (%)")
                ax.set_title(f"{ttl} pada fold validasi: {tag}")
                ax.grid(alpha=0.3)
            axes[0].legend(fontsize=7)
            fig.tight_layout()
            fig.savefig(a.out / f"kurva_{tag}.png", dpi=300)
            plt.close(fig)
            print(f"\nGambar kurva: {a.out / f'kurva_{tag}.png'}")
        except ImportError:
            print("\n(matplotlib belum terpasang: pip install matplotlib untuk gambar kurva)")

    # ---- paired comparison between tags
    tags = [t for t in per_tag_folds if len(per_tag_folds[t]) > 1]
    if len(tags) >= 2:
        print("\n" + "=" * 78)
        print("PERBANDINGAN BERPASANGAN antar model (fold yang sama, test hold-out)")
        for t1, t2 in itertools.combinations(tags, 2):
            common = sorted(set(per_tag_folds[t1]) & set(per_tag_folds[t2]))
            if len(common) < 3:
                continue
            print(f"\n{t1} vs {t2} | n fold berpasangan = {len(common)}")
            for k in ("mAP50", "mAP5095", "F1"):
                d = np.array([100 * (per_tag_folds[t1][f]["test"][k] - per_tag_folds[t2][f]["test"][k])
                              for f in common])
                s = stats(d)
                p, pmin = wilcoxon_exact(d)
                print(f"  {NAME[k]:<14} selisih {f1(s['mean'], 2)} (CI 95% [{f1(s['lo'], 2)}; {f1(s['hi'], 2)}]), "
                      f"Wilcoxon p = {f1(p, 4) if p == p else '-'}")
            print(f"  Catatan: dengan n = {len(common)} pasangan, p dua sisi terkecil yang mungkin = "
                  f"{f1(pmin, 4)}. Kalau itu > 0,05, kata 'signifikan' tidak bisa dipakai lewat uji ini; "
                  "andalkan CI selisih.")
    print(f"\nSemua berkas ditulis ke: {a.out}")


if __name__ == "__main__":
    main()