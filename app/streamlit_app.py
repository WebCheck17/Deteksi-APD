"""APD Monitoring Dashboard (Streamlit + YOLOv8, 7 kelas).

Kelas model : person, helmet, mask, vest, no_helmet, no_mask, no_vest
Jalankan    : streamlit run app/streamlit_app.py
Paket opsional untuk webcam dan video yang bisa diputar di browser:
    pip install streamlit-webrtc imageio-ffmpeg
Kamera HP lewat scrcpy (Windows):
    pip install mss pygetwindow
"""
from __future__ import annotations

import collections
import shutil
import subprocess
import tempfile
import threading
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import pandas as pd
import streamlit as st
from ultralytics import YOLO
import yaml

try:
    import av
    from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

    WEBRTC_OK = True
    RTC_CONFIG = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
except ImportError:
    WEBRTC_OK = False
    VideoProcessorBase = object  # type: ignore[assignment,misc]

st.set_page_config(layout="wide", page_title="APD Monitoring Dashboard")

DEFAULT_WEIGHTS = "models/best.pt"
"
EXPECTED = {"person", "helmet", "mask", "vest", "no_helmet", "no_mask", "no_vest"}
VIOL = ("no_helmet", "no_mask", "no_vest")
ASSIGN_MIN = 0.5      # kotak pelanggaran dianggap milik orang bila >= 50% luasnya ada di dalam kotak orang
COLOR_OK, COLOR_BAD, COLOR_ITEM = (0, 200, 0), (0, 0, 255), (255, 180, 0)
HERE = Path(__file__).resolve().parent
ROOTS = [Path.cwd(), HERE, HERE.parent]


# ------------------------------------------------------------------ logika ----
def parse(res, names: dict[int, str]) -> list[dict]:
    """Hasil Ultralytics -> list deteksi {cls, conf, box, tid}."""
    out: list[dict] = []
    boxes = res.boxes
    if boxes is None or len(boxes) == 0:
        return out
    for i in range(len(boxes)):
        b = boxes[i]
        c = int(b.cls[0])
        out.append({"cls": names.get(c, str(c)), "conf": float(b.conf[0]),
                    "box": tuple(float(v) for v in b.xyxy[0].tolist()),
                    "tid": int(b.id[0]) if b.id is not None else None})
    return out


def containment(inner: tuple, outer: tuple) -> float:
    """Bagian luas kotak `inner` yang berada di dalam kotak `outer` (0..1)."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def analyze(dets: list[dict]) -> list[dict]:
    """Kelompokkan deteksi jadi 'entitas pekerja'.

    Tiap kotak person jadi satu entitas; kotak no_* dipasangkan ke person yang paling
    melingkupinya. Kotak no_* tanpa person di sekitarnya jadi entitas sendiri.
    """
    persons = [d for d in dets if d["cls"] == "person"]
    ents = [{"box": p["box"], "tid": p["tid"], "idx": i, "viols": {}} for i, p in enumerate(persons)]
    for v in (d for d in dets if d["cls"] in VIOL):
        best, best_c = None, 0.0
        for e in ents:
            c = containment(v["box"], e["box"])
            if c > best_c:
                best, best_c = e, c
        if best is not None and best_c >= ASSIGN_MIN:
            best["viols"][v["cls"]] = max(best["viols"].get(v["cls"], 0.0), v["conf"])
        else:
            ents.append({"box": v["box"], "tid": v["tid"], "idx": len(ents), "viols": {v["cls"]: v["conf"]}})
    return ents


def stats_of(ents: list[dict]) -> dict:
    bad = [e for e in ents if e["viols"]]
    return {"workers": len(ents), "ok": len(ents) - len(bad), "bad": len(bad),
            **{v: sum(1 for e in ents if v in e["viols"]) for v in VIOL}}


class Stabilizer:
    """Catat pelanggaran hanya bila muncul pada N frame berturut-turut (dan sekali per orang)."""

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


def draw(frame, dets: list[dict], ents: list[dict]):
    """Hijau = orang patuh, merah = orang/objek pelanggaran, biru = APD terpasang."""
    out = frame.copy()
    persons = [d for d in dets if d["cls"] == "person"]
    for d, e in zip(persons, ents[:len(persons)]):
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        color = COLOR_BAD if e["viols"] else COLOR_OK
        tag = "person | " + (",".join(e["viols"]) if e["viols"] else "OK")
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)
        cv2.putText(out, tag, (x1, max(15, y1 - 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 2)
    for d in dets:
        if d["cls"] == "person":
            continue
        x1, y1, x2, y2 = (int(v) for v in d["box"])
        color = COLOR_BAD if d["cls"] in VIOL else COLOR_ITEM
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 1)
        cv2.putText(out, f"{d['cls']} {d['conf']:.2f}", (x1, min(out.shape[0] - 4, y2 + 14)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.45, color, 1)
    return out


# ------------------------------------------------------------------- state ----
def add_log(source: str, key, vtype: str, conf: float) -> None:
    st.session_state.log.append({"Waktu": datetime.now().strftime("%H:%M:%S"), "Sumber": source,
                                 "ID": key, "Pelanggaran": vtype, "Confidence": round(conf, 2)})
    st.toast(f"{vtype} terdeteksi (ID {key})", icon="🚨")


def show_log(slot) -> None:
    if st.session_state.log:
        slot.dataframe(pd.DataFrame(st.session_state.log[::-1][:200]), use_container_width=True)
    else:
        slot.info("Belum ada pelanggaran tercatat.")


def make_kpis():
    cols = st.columns(6)
    labels = ["Total pekerja", "Patuh", "Tanpa helm", "Tanpa masker", "Tanpa rompi", "Kepatuhan"]
    slots = [c.empty() for c in cols]

    def render(s: dict) -> None:
        pct = f"{100 * s['ok'] / s['workers']:.0f}%" if s["workers"] else "-"
        vals = [s["workers"], s["ok"], s["no_helmet"], s["no_mask"], s["no_vest"], pct]
        for slot, lab, v in zip(slots, labels, vals):
            slot.metric(lab, v)
    render({"workers": 0, "ok": 0, "no_helmet": 0, "no_mask": 0, "no_vest": 0})
    return render


@st.cache_resource
def load_model(path: str):
    m = YOLO(path, task="detect")
    p = Path(path)
    if p.is_dir() and (p / "metadata.yaml").exists():
        meta = yaml.safe_load((p / "metadata.yaml").read_text(encoding="utf-8"))
        names = meta.get("names", {})
    else:
        names = m.names
    return m, {int(k): str(v) for k, v in names.items()}


def resolve(p: str) -> Path | None:
    q = Path(p)
    for c in ([q] if q.is_absolute() else [r / q for r in ROOTS]):
        if c.exists():
            return c
    return None


# ------------------------------------------------------------------- video ----
def to_h264(src: Path, dst: Path) -> bool:
    exe = shutil.which("ffmpeg")
    if exe is None:
        try:
            import imageio_ffmpeg
            exe = imageio_ffmpeg.get_ffmpeg_exe()
        except Exception:
            return False
    r = subprocess.run([exe, "-y", "-i", str(src), "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-an", str(dst)],
                       capture_output=True)
    return r.returncode == 0 and dst.exists()


def process_video(model, names, src: Path, out_dir: Path, conf, iou, imgsz, min_frames, kpi, feed) -> dict:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError("Video tidak bisa dibuka")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    raw = out_dir / "annotated_raw.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    stab, prog, i = Stabilizer(min_frames), st.progress(0.0), 0
    workers = set()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.track(frame, conf=conf, iou=iou, imgsz=imgsz, persist=i > 0,
                          tracker="bytetrack.yaml", verbose=False)[0]
        dets = parse(res, names)
        ents = analyze(dets)
        for e in ents:
            workers.add(e["tid"] if e["tid"] is not None else f"i{i}-{e['idx']}")
        for key, vt, c in stab.update(ents):
            add_log("video", key, vt, c)
        ann = draw(frame, dets, ents)
        writer.write(ann)
        if i % 3 == 0:
            kpi(stats_of(ents))
            feed.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        i += 1
        prog.progress(min(1.0, i / total))
    cap.release()
    writer.release()
    final = out_dir / "annotated.mp4"
    playable = to_h264(raw, final)
    if not playable:
        shutil.copy2(raw, final)
    return {"out": str(final), "playable": playable, "frames": i,
            "unique_workers": len(workers), "violators": len({k for k, _ in stab.logged}),
            "per_type": {v: len({k for k, t in stab.logged if t == v}) for v in VIOL}}


# ------------------------------------------------------------------- webcam ----
class PPEProcessor(VideoProcessorBase):  # type: ignore[misc]
    """Deteksi + pelacakan per frame webcam; hasilnya dibaca thread utama lewat lock."""

    def __init__(self) -> None:
        self.model, self.names = None, {}
        self.conf, self.iou, self.imgsz, self.min_frames = 0.5, 0.5, 640, 5
        self.lock = threading.Lock()
        self.stats = {"workers": 0, "ok": 0, "no_helmet": 0, "no_mask": 0, "no_vest": 0}
        self.events: collections.deque = collections.deque()
        self.stab, self.first = Stabilizer(5), True

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        if self.model is None:
            return frame
        self.stab.min = max(1, self.min_frames)
        res = self.model.track(img, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
                               persist=not self.first, tracker="bytetrack.yaml", verbose=False)[0]
        self.first = False
        dets = parse(res, self.names)
        ents = analyze(dets)
        with self.lock:
            self.stats = stats_of(ents)
            self.events.extend(self.stab.update(ents))
        return av.VideoFrame.from_ndarray(draw(img, dets, ents), format="bgr24")


# --------------------------------------------------------------------- main ----
def main() -> None:
    if "log" not in st.session_state:
        st.session_state.log = []

    st.title("🦺 APD Safety Monitoring Dashboard")
    st.caption("YOLOv8 · kelas: person, helmet, mask, vest, no_helmet, no_mask, no_vest")

    with st.sidebar:
        st.header("Konfigurasi")
        weights_txt = st.text_input("Path weights (.pt)", DEFAULT_WEIGHTS)
        up = st.file_uploader("...atau unggah .pt", type=["pt"])
        conf = st.slider("Confidence threshold", 0.0, 1.0, 0.5, 0.05)
        iou = st.slider("IoU NMS", 0.1, 0.9, 0.5, 0.05)
        imgsz = st.selectbox("Image size", [416, 512, 640, 960], index=2)
        min_frames = st.slider("Pelanggaran dicatat setelah N frame", 1, 15, 5,
                               help="Video dan webcam. Mengurangi alarm palsu dari deteksi sesaat.")
        source = st.radio("Sumber", ["Upload Gambar", "Upload Video", "Webcam", "Kamera HP (scrcpy)"])
        if st.button("Reset log pelanggaran"):
            st.session_state.log = []

    if up is not None:
        tmp = Path(tempfile.gettempdir()) / f"upload_{up.name}"
        tmp.write_bytes(up.getvalue())
        weights = tmp
    else:
        weights = resolve(weights_txt)
    if weights is None:
        st.error(f"Weights tidak ditemukan: {weights_txt}")
        return
    model, names = load_model(str(weights))
    missing = EXPECTED - set(names.values())
    if missing:
        st.warning(f"Kelas berikut tidak ada di model: {sorted(missing)}. Pastikan weights benar.")
    st.caption(f"Model: `{weights.name}`")

    kpi = make_kpis()
    feed = st.empty()
    st.subheader("Log pelanggaran")
    log_slot = st.empty()

    if source == "Upload Gambar":
        file = st.file_uploader("Unggah gambar", type=["jpg", "jpeg", "png"])
        if file:
            img = cv2.imdecode(np.frombuffer(file.getvalue(), dtype="uint8"), cv2.IMREAD_COLOR)
            if img is None:
                st.error("Gambar tidak bisa dibaca")
                return
            res = model.predict(img, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
            dets = parse(res, names)
            ents = analyze(dets)
            s = stats_of(ents)
            kpi(s)
            feed.image(cv2.cvtColor(draw(img, dets, ents), cv2.COLOR_BGR2RGB), channels="RGB",
                       use_container_width=True)
            key = (file.name, file.size, str(weights), conf, iou, imgsz)
            if st.session_state.get("image_key") != key:      # catat sekali per gambar/pengaturan
                st.session_state["image_key"] = key
                for k, vt, c in Stabilizer(1).update(ents):
                    add_log("gambar", k, vt, c)
            if s["bad"]:
                st.error(f"{s['bad']} dari {s['workers']} pekerja melanggar: "
                         + ", ".join(f"{v} x{s[v]}" for v in VIOL if s[v]))
            else:
                st.success("Tidak ada pelanggaran terdeteksi" if s["workers"] else "Tidak ada pekerja terdeteksi")

    elif source == "Upload Video":
        file = st.file_uploader("Unggah video", type=["mp4", "avi", "mov"])
        if file:
            key = (file.name, file.size, str(weights), conf, iou, imgsz, min_frames)
            if st.session_state.get("video_key") != key:      # jangan proses ulang tiap rerun
                out_dir = Path(tempfile.mkdtemp())
                src = out_dir / Path(file.name).name
                src.write_bytes(file.getvalue())
                st.session_state.log = []
                try:
                    st.session_state["video_result"] = process_video(
                        model, names, src, out_dir, conf, iou, imgsz, min_frames, kpi, feed)
                except RuntimeError as exc:
                    st.error(str(exc))
                    return
                st.session_state["video_key"] = key
            r = st.session_state["video_result"]
            feed.empty()
            st.success(f"Selesai: {r['frames']} frame, {r['unique_workers']} pekerja unik, "
                       f"{r['violators']} melanggar ({', '.join(f'{v} x{n}' for v, n in r['per_type'].items())})")
            if r["playable"]:
                st.video(r["out"])
            else:
                st.warning("ffmpeg tidak ditemukan, video mungkin tidak bisa diputar di browser. "
                           "Unduh saja, atau jalankan: pip install imageio-ffmpeg")
            st.download_button("Unduh video hasil", Path(r["out"]).read_bytes(), "annotated.mp4", "video/mp4")

    elif source == "Webcam":
        if not WEBRTC_OK:
            st.error("Paket webcam belum terpasang. Jalankan `pip install streamlit-webrtc`, lalu restart Streamlit.")
            return
        st.info("Klik START, lalu izinkan kamera. Buka lewat http://localhost:8501 (bukan lewat IP).")
        ctx = webrtc_streamer(key="apd-webcam", video_processor_factory=PPEProcessor,
                              media_stream_constraints={"video": {"width": {"ideal": 640},
                                                                  "height": {"ideal": 480}}, "audio": False},
                              rtc_configuration=RTC_CONFIG, async_processing=True)
        while ctx.state.playing:
            p = ctx.video_processor
            if p is not None:
                p.model, p.names = model, names
                p.conf, p.iou, p.imgsz, p.min_frames = conf, iou, imgsz, min_frames
                with p.lock:
                    s, evs = dict(p.stats), list(p.events)
                    p.events.clear()
                kpi(s)
                for k, vt, c in evs:
                    add_log("webcam", k, vt, c)
                if evs:
                    show_log(log_slot)
            time.sleep(0.4)

    else:  # Kamera HP lewat scrcpy: tangkap jendela scrcpy di layar (Windows)
        try:
            import mss
            import pygetwindow as gw
        except ImportError:
            st.error("Jalankan: `pip install mss pygetwindow`, lalu restart Streamlit.")
            return
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)   # koordinat benar di layar berskala
        except Exception:
            pass
        st.info("Di terminal lain jalankan salah satu:\n\n"
                "- Kamera langsung (scrcpy 2.2+, Android 12+): "
                "`scrcpy --video-source=camera --camera-facing=back --no-audio --window-title=scrcpy-hp --window-borderless`\n"
                "- Layar HP (buka aplikasi Kamera di HP): "
                "`scrcpy --no-audio --max-size=1024 --window-title=scrcpy-hp --window-borderless`\n\n"
                "Jendela scrcpy harus terlihat penuh di layar (tidak diminimalkan dan tidak tertutup jendela lain).")
        title = st.text_input("Judul jendela scrcpy", "scrcpy-hp")
        run = st.checkbox("Jalankan deteksi")
        if run:
            wins = gw.getWindowsWithTitle(title)
            if not wins:
                st.error("Jendela scrcpy tidak ditemukan. Jalankan scrcpy dengan --window-title sesuai judul di atas.")
                return
            win = wins[0]
            if win.isMinimized or win.width <= 0 or win.height <= 0:
                st.error("Jendela scrcpy diminimalkan atau ukurannya nol. Tampilkan jendelanya, lalu centang ulang.")
                return
            stab, n = Stabilizer(min_frames), 0
            region = {"left": win.left, "top": win.top, "width": win.width, "height": win.height}
            with mss.mss() as sct:
                while True:     # berhenti sendiri saat kotak "Jalankan deteksi" dibuang (Streamlit menjalankan ulang skrip)
                    if n % 30 == 0:                        # ikuti jendela bila dipindah
                        try:
                            region = {"left": win.left, "top": win.top, "width": win.width, "height": win.height}
                        except Exception:
                            pass
                    frame = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                    res = model.track(frame, conf=conf, iou=iou, imgsz=imgsz, persist=n > 0,
                                      tracker="bytetrack.yaml", verbose=False)[0]
                    n += 1
                    dets = parse(res, names)
                    ents = analyze(dets)
                    kpi(stats_of(ents))
                    new = stab.update(ents)
                    for k, vt, c in new:
                        add_log("scrcpy", k, vt, c)
                    if new:
                        show_log(log_slot)
                    feed.image(cv2.cvtColor(draw(frame, dets, ents), cv2.COLOR_BGR2RGB), channels="RGB",
                               use_container_width=True)

    show_log(log_slot)
    if st.session_state.log:
        df = pd.DataFrame(st.session_state.log)
        st.download_button("Unduh log CSV", df.to_csv(index=False), "pelanggaran_apd.csv", "text/csv")


if __name__ == "__main__":
    main()