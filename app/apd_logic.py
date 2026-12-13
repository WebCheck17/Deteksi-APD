"""Logika deteksi APD tanpa Streamlit: ambang per kelas, filter containment, resolusi konflik, voting.

Dipakai bersama oleh main.py (dashboard webcam) dan demo_batch.py (evaluasi di data uji).
"""
from __future__ import annotations

import collections

import cv2

EXPECTED = {"person", "helmet", "mask", "vest", "no_helmet", "no_mask", "no_vest"}
VIOL = ("no_helmet", "no_mask", "no_vest")
ATTRS = ("helmet", "mask", "vest", "no_helmet", "no_mask", "no_vest")
PAIRS = (("helmet", "no_helmet"), ("mask", "no_mask"), ("vest", "no_vest"))

# Inferensi awal cukup rendah agar kandidat objek kecil tertangkap sebelum disaring per kelas
BASE_CONF, BASE_IOU = 0.20, 0.55

# Ambang kepercayaan terkalibrasi untuk webcam laptop (setengah badan - penuh)
DEFAULT_THR = {
    "person": 0.45,
    "helmet": 0.38,
    "no_helmet": 0.36,
    "vest": 0.38,
    "no_vest": 0.36,
    "mask": 0.30,
    "no_mask": 0.28,
}

CONTAIN_MIN = 0.30
PERSON_PAD = 0.08      # toleransi 8% di sekitar kotak person agar helm/rompi di tepi tidak terbuang
CONFLICT_IOU = 0.45
VOTE_WINDOW = 5        # mayoritas 3 dari 5 frame terakhir agar status stabil tanpa flicker
COLOR_OK, COLOR_BAD, COLOR_ITEM = (0, 200, 0), (0, 0, 255), (255, 180, 0)


# ----------------------------------------------------------- pasca-proses ----
def parse(res, names: dict[int, str]) -> list[dict]:
    out: list[dict] = []
    boxes = res.boxes
    if boxes is None or len(boxes) == 0:
        return out
    for i in range(len(boxes)):
        b = boxes[i]
        c = int(b.cls[0])
        out.append({
            "cls": names.get(c, str(c)),
            "conf": float(b.conf[0]),
            "box": tuple(float(v) for v in b.xyxy[0].tolist()),
            "tid": int(b.id[0]) if b.id is not None else None,
        })
    return out


def expand_box(box: tuple, pad: float = PERSON_PAD) -> tuple:
    """Perluas kotak person sedikit agar helm di atas kepala atau rompi di bawah tetap tercakup."""
    w = box[2] - box[0]
    h = box[3] - box[1]
    dx, dy = w * pad, h * pad
    return (box[0] - dx, box[1] - dy, box[2] + dx, box[3] + dy)


def containment(inner: tuple, outer: tuple) -> float:
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    return inter / max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))


def iou(a: tuple, b: tuple) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / max(1e-9, union)


def filter_conf(dets: list[dict], thr: dict[str, float]) -> list[dict]:
    """Langkah 2: ambang kepercayaan per kelas."""
    return [d for d in dets if d["conf"] >= thr.get(d["cls"], 0.45)]


def containment_filter(dets: list[dict], min_frac: float = CONTAIN_MIN) -> list[dict]:
    """Langkah 3: APD dipertahankan bila >= min_frac luasnya ada di dalam kotak person (dengan margin)."""
    persons = [d for d in dets if d["cls"] == "person"]
    padded_persons = [expand_box(p["box"]) for p in persons]
    keep = list(persons)
    for d in dets:
        if d["cls"] != "person" and any(containment(d["box"], pb) >= min_frac for pb in padded_persons):
            keep.append(d)
    return keep


def resolve_conflicts(dets: list[dict], iou_thr: float = CONFLICT_IOU) -> list[dict]:
    """Langkah 4: pasangan berlawanan pada posisi sama (IoU > iou_thr), pertahankan skor tertinggi."""
    drop: set[int] = set()
    for pos, neg in PAIRS:
        for a in (d for d in dets if d["cls"] == pos):
            for b in (d for d in dets if d["cls"] == neg):
                if id(a) in drop or id(b) in drop:
                    continue
                if iou(a["box"], b["box"]) > iou_thr:
                    drop.add(id(a) if a["conf"] < b["conf"] else id(b))
    return [d for d in dets if id(d) not in drop]


def build_entities(dets: list[dict], keep_orphans: bool = False) -> list[dict]:
    """Satu entitas per kotak person; APD dipasangkan ke person yang paling melingkupinya."""
    persons = [d for d in dets if d["cls"] == "person"]
    ents = [
        {"box": p["box"], "pad_box": expand_box(p["box"]), "tid": p["tid"], "idx": i, "attrs": {}}
        for i, p in enumerate(persons)
    ]
    for d in (d for d in dets if d["cls"] != "person"):
        best, best_c = None, 0.0
        for e in ents:
            c = containment(d["box"], e["pad_box"])
            if c > best_c:
                best, best_c = e, c
        if best is not None and best_c >= CONTAIN_MIN:
            best["attrs"][d["cls"]] = max(best["attrs"].get(d["cls"], 0.0), d["conf"])
        elif keep_orphans and d["cls"] in VIOL:
            ents.append({
                "box": d["box"],
                "pad_box": d["box"],
                "tid": d["tid"],
                "idx": len(ents),
                "attrs": {d["cls"]: d["conf"]},
            })
    return ents


class Smoother:
    """Langkah 5: voting per ID. Status APD dianggap ada bila muncul di mayoritas dari `window` frame terakhir."""

    def __init__(self, window: int = VOTE_WINDOW) -> None:
        self.w, self.hist, self.last = max(1, window), {}, {}
        self.ttl: dict[int, int] = {}

    def update(self, ents: list[dict]) -> None:
        need = self.w // 2 + 1
        active_tids = set()

        for e in ents:
            e["has"], e["viols"] = set(), {}
            tid = e["tid"]
            if tid is None or self.w == 1:
                e["has"] = set(e["attrs"])
                e["viols"] = {c: v for c, v in e["attrs"].items() if c in VIOL}
                continue

            active_tids.add(tid)
            self.ttl[tid] = 0
            h = self.hist.setdefault(tid, {c: collections.deque(maxlen=self.w) for c in ATTRS})
            for c in ATTRS:
                present = c in e["attrs"]
                h[c].append(1 if present else 0)
                if present:
                    self.last[(tid, c)] = e["attrs"][c]
                if sum(h[c]) >= need:
                    e["has"].add(c)

            for pos, neg in PAIRS:
                if pos in e["has"] and neg in e["has"]:
                    keep_pos = (sum(h[pos]), self.last.get((tid, pos), 0)) >= (
                        sum(h[neg]),
                        self.last.get((tid, neg), 0),
                    )
                    e["has"].discard(neg if keep_pos else pos)

            e["viols"] = {c: self.last.get((tid, c), 0.5) for c in e["has"] if c in VIOL}

        # Bersihkan riwayat ID yang sudah lama hilang dari kamera (> 60 frame)
        for tid in list(self.ttl.keys()):
            if tid not in active_tids:
                self.ttl[tid] += 1
                if self.ttl[tid] > 60:
                    self.ttl.pop(tid, None)
                    self.hist.pop(tid, None)
                    for c in ATTRS:
                        self.last.pop((tid, c), None)


def stats_of(ents: list[dict]) -> dict:
    bad = [e for e in ents if e["viols"]]
    return {
        "workers": len(ents),
        "ok": len(ents) - len(bad),
        "bad": len(bad),
        **{v: sum(1 for e in ents if v in e["viols"]) for v in VIOL},
    }


class Stabilizer:
    """Catat pelanggaran sekali per orang, setelah muncul N frame berturut-turut."""

    def __init__(self, min_frames: int) -> None:
        self.min, self.streak, self.logged = max(1, min_frames), {}, set()

    def update(self, ents: list[dict]) -> list[tuple]:
        seen, new = set(), []
        for e in ents:
            key = e["tid"] if e["tid"] is not None else f"i{e['idx']}"
            for vt, conf in e["viols"].items():
                k = (key, vt)
                seen.add(k)
                self.streak[k] = self.streak.get(k, 0) + 1
                if self.streak[k] >= self.min and k not in self.logged:
                    self.logged.add(k)
                    new.append((key, vt, conf))
        for k in [k for k in self.streak if k not in seen]:
            del self.streak[k]
        return new


class Pipeline:
    """Seluruh alur per frame. track=True: ByteTrack + voting; track=False: satu gambar tanpa smoothing."""

    def __init__(self, model, names, thr, imgsz=640, contain_on=True, min_frames=5, track=True) -> None:
        self.model, self.names, self.thr, self.imgsz = model, names, dict(thr), imgsz
        self.contain_on, self.track, self.n = contain_on, track, 0
        self.smoother = Smoother(VOTE_WINDOW if track else 1)
        self.stab = Stabilizer(min_frames if track else 1)

    def run(self, frame):
        if self.track:
            res = self.model.track(
                frame,
                conf=BASE_CONF,
                iou=BASE_IOU,
                imgsz=self.imgsz,
                persist=self.n > 0,
                tracker="bytetrack.yaml",
                verbose=False,
            )[0]
        else:
            res = self.model.predict(
                frame,
                conf=BASE_CONF,
                iou=BASE_IOU,
                imgsz=self.imgsz,
                verbose=False,
            )[0]
        self.n += 1
        dets = filter_conf(parse(res, self.names), self.thr)
        if self.contain_on:
            dets = containment_filter(dets)
        dets = resolve_conflicts(dets)
        ents = build_entities(dets, keep_orphans=not self.contain_on)
        self.smoother.update(ents)
        return dets, ents, self.stab.update(ents)


def draw(frame, dets: list[dict], ents: list[dict]):
    """Hijau = patuh, merah = melanggar. Teks di kotak person memuat ID dan APD hasil voting."""
    out = frame.copy()
    persons = [d for d in dets if d["cls"] == "person"]
    for d, e in zip(persons, ents[: len(persons)]):
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        color = COLOR_BAD if e["viols"] else COLOR_OK
        who = f"#{e['tid']} " if e["tid"] is not None else ""
        tag = f"{who}" + (",".join(sorted(e["has"])) if e["has"] else "memindai...")
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, tag, (x1, max(18, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.52, color, 2)
    for d in dets:
        if d["cls"] == "person":
            continue
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        color = COLOR_BAD if d["cls"] in VIOL else COLOR_ITEM
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        cv2.putText(
            out,
            f"{d['cls']} {d['conf']:.2f}",
            (x1, min(out.shape[0] - 4, y2 + 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            color,
            1,
        )
    return out