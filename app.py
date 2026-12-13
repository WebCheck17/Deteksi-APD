"""APD Monitoring Dashboard (Streamlit + YOLOv8, 7 kelas) dengan pasca-pemrosesan anti false positive.

Alur tiap frame:
  1. model.predict/track(conf=0.20, iou=0.45)        deteksi mentah, ambang rendah
  2. ambang per kelas                                person >= 0.65, helmet/vest >= 0.40, no_* >= 0.35, mask/no_mask >= 0.22
  3. filter containment                              APD dibuang bila < 40% luasnya ada di dalam kotak person
  4. resolusi konflik                                helmet/no_helmet, mask/no_mask, vest/no_vest dengan IoU > 0.5: skor tertinggi menang
  5. voting 3 frame per ID (ByteTrack)               status APD ditampilkan bila muncul di >= 2 dari 3 frame terakhir

Jalankan : streamlit run app.py
Paket    : pip install streamlit ultralytics streamlit-webrtc imageio-ffmpeg mss pygetwindow
Catatan  : filter ini hanya mengurangi false positive pada demo; metrik mAP dari val() dihitung tanpa filter.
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

try:
    import av
    from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

    WEBRTC_OK = True
    RTC_CONFIG = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
except ImportError:
    WEBRTC_OK = False
    VideoProcessorBase = object  # type: ignore[assignment,misc]

from apd_logic import BASE_CONF, BASE_IOU, DEFAULT_THR, EXPECTED, VIOL, Pipeline, draw, stats_of  # noqa: E402

st.set_page_config(layout="wide", page_title="APD Monitoring Dashboard")

DEFAULT_WEIGHTS = "models/best.pt"
HERE = Path(__file__).resolve().parent
ROOTS = [Path.cwd(), HERE, HERE.parent]


# ------------------------------------------------------------------- state ----
def add_log(source: str, key, vtype: str, conf: float, toast: bool = True) -> None:
    st.session_state.log.append({
        "Waktu": datetime.now().strftime("%H:%M:%S"),
        "Sumber": source,
        "ID": key,
        "Pelanggaran": vtype,
        "Confidence": round(conf, 2),
    })
    now = time.time()
    if toast and now - st.session_state.get("last_toast", 0.0) > 3.0:
        st.session_state["last_toast"] = now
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


def to_ui_rgb(frame_bgr: np.ndarray, max_w: int = 960) -> np.ndarray:
    h, w = frame_bgr.shape[:2]
    if w > max_w:
        scale = max_w / w
        frame_bgr = cv2.resize(frame_bgr, (max_w, int(h * scale)), interpolation=cv2.INTER_AREA)
    return cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)


@st.cache_resource
def load_model(path: str) -> YOLO:
    return YOLO(path)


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
    r = subprocess.run(
        [exe, "-y", "-i", str(src), "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-an", str(dst)],
        capture_output=True,
    )
    return r.returncode == 0 and dst.exists()


def process_video(pipe: Pipeline, src: Path, out_dir: Path, kpi, feed, ui_step: int = 6) -> dict:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise RuntimeError("Video tidak bisa dibuka")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    raw = out_dir / "annotated_raw.mp4"
    writer = cv2.VideoWriter(str(raw), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))
    prog, i, workers = st.progress(0.0), 0, set()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        dets, ents, new = pipe.run(frame)
        for e in ents:
            workers.add(e["tid"] if e["tid"] is not None else f"i{i}-{e['idx']}")
        for key, vt, c in new:
            add_log("video", key, vt, c, toast=(i % 15 == 0))
        ann = draw(frame, dets, ents)
        writer.write(ann)
        if i % ui_step == 0:
            kpi(stats_of(ents))
            feed.image(to_ui_rgb(ann), channels="RGB", use_container_width=True)
        i += 1
        prog.progress(min(1.0, i / total))

    cap.release()
    writer.release()
    final = out_dir / "annotated.mp4"
    playable = to_h264(raw, final)
    if not playable:
        shutil.copy2(raw, final)
    return {
        "out": str(final),
        "playable": playable,
        "frames": i,
        "unique_workers": len(workers),
        "violators": len({k for k, _ in pipe.stab.logged}),
        "per_type": {v: len({k for k, t in pipe.stab.logged if t == v}) for v in VIOL},
    }


# ------------------------------------------------------------------ webcam ----
class PPEProcessor(VideoProcessorBase):  # type: ignore[misc]
    def __init__(self) -> None:
        self.model, self.names, self.cfg, self.pipe = None, {}, {}, None
        self.lock = threading.Lock()
        self.stats = {"workers": 0, "ok": 0, "no_helmet": 0, "no_mask": 0, "no_vest": 0}
        self.events: collections.deque = collections.deque()

    def recv(self, frame):
        img = frame.to_ndarray(format="bgr24")
        if self.model is None:
            return frame
        if self.pipe is None:
            self.pipe = Pipeline(
                self.model, self.names, self.cfg["thr"], self.cfg["imgsz"],
                self.cfg["contain"], self.cfg["min_frames"],
            )
        self.pipe.thr, self.pipe.imgsz, self.pipe.contain_on = (
            self.cfg["thr"], self.cfg["imgsz"], self.cfg["contain"]
        )
        self.pipe.stab.min = max(1, self.cfg["min_frames"])
        dets, ents, new = self.pipe.run(img)
        with self.lock:
            self.stats = stats_of(ents)
            self.events.extend(new)
        return av.VideoFrame.from_ndarray(draw(img, dets, ents), format="bgr24")


# -------------------------------------------------------------------- main ----
def main() -> None:
    if "log" not in st.session_state:
        st.session_state.log = []

    st.title("🦺 APD Safety Monitoring Dashboard")
    st.caption("YOLOv8m · person, helmet, mask, vest, no_helmet, no_mask, no_vest")

    with st.sidebar:
        st.header("Konfigurasi")
        weights_txt = st.text_input("Path weights (.pt)", DEFAULT_WEIGHTS)
        up = st.file_uploader("...atau unggah .pt", type=["pt"])
        imgsz = st.selectbox("Image size", [416, 512, 640, 960], index=1)
        with st.expander("Ambang confidence per kelas", expanded=False):
            thr = {c: st.number_input(c, 0.05, 0.95, v, 0.01) for c, v in DEFAULT_THR.items()}
        contain = st.checkbox("Buang APD di luar kotak person (>= 40%)", value=True)
        min_frames = st.slider(
            "Pelanggaran dicatat setelah N frame", 1, 15, 5,
            help="Video dan kamera. Mengurangi alarm dari deteksi sesaat.",
        )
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

    model = load_model(str(weights))
    names = {int(k): str(v) for k, v in model.names.items()}
    missing = EXPECTED - set(names.values())
    if missing:
        st.warning(f"Kelas berikut tidak ada di model: {sorted(missing)}. Pastikan weights benar.")
    st.caption(f"Model: `{weights.name}` · deteksi mentah conf {BASE_CONF}, IoU {BASE_IOU}, lalu disaring per kelas")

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
            dets, ents, new = Pipeline(model, names, thr, imgsz, contain, 1, track=False).run(img)
            s = stats_of(ents)
            kpi(s)
            feed.image(to_ui_rgb(draw(img, dets, ents)), channels="RGB", use_container_width=True)
            key = (file.name, file.size, str(weights), imgsz, contain, tuple(sorted(thr.items())))
            if st.session_state.get("image_key") != key:
                st.session_state["image_key"] = key
                for k, vt, c in new:
                    add_log("gambar", k, vt, c, toast=True)
            if s["bad"]:
                st.error(
                    f"{s['bad']} dari {s['workers']} pekerja melanggar: "
                    + ", ".join(f"{v} x{s[v]}" for v in VIOL if s[v])
                )
            else:
                st.success("Tidak ada pelanggaran terdeteksi" if s["workers"] else "Tidak ada pekerja terdeteksi")

    elif source == "Upload Video":
        file = st.file_uploader("Unggah video", type=["mp4", "avi", "mov"])
        if file:
            key = (file.name, file.size, str(weights), imgsz, contain, min_frames, tuple(sorted(thr.items())))
            if st.session_state.get("video_key") != key:
                out_dir = Path(tempfile.mkdtemp())
                src = out_dir / Path(file.name).name
                src.write_bytes(file.getvalue())
                st.session_state.log = []
                try:
                    st.session_state["video_result"] = process_video(
                        Pipeline(model, names, thr, imgsz, contain, min_frames), src, out_dir, kpi, feed, ui_step=6
                    )
                except RuntimeError as exc:
                    st.error(str(exc))
                    return
                st.session_state["video_key"] = key
            r = st.session_state["video_result"]
            feed.empty()
            st.success(
                f"Selesai: {r['frames']} frame, {r['unique_workers']} pekerja unik, "
                f"{r['violators']} melanggar ({', '.join(f'{v} x{n}' for v, n in r['per_type'].items())})"
            )
            if r["playable"]:
                st.video(r["out"])
            else:
                st.warning(
                    "ffmpeg tidak ditemukan, video mungkin tidak bisa diputar di browser. "
                    "Unduh saja, atau jalankan: pip install imageio-ffmpeg"
                )
            st.download_button("Unduh video hasil", Path(r["out"]).read_bytes(), "annotated.mp4", "video/mp4")

    elif source == "Webcam":
        if not WEBRTC_OK:
            st.error("Paket webcam belum terpasang. Jalankan `pip install streamlit-webrtc`, lalu restart Streamlit.")
            return
        st.info("Klik START, lalu izinkan kamera. Buka lewat http://localhost:8501 (bukan lewat IP).")
        ctx = webrtc_streamer(
            key="apd-webcam",
            video_processor_factory=PPEProcessor,
            media_stream_constraints={"video": {"width": {"ideal": 640}, "height": {"ideal": 480}}, "audio": False},
            rtc_configuration=RTC_CONFIG,
            async_processing=True,
        )
        while ctx.state.playing:
            p = ctx.video_processor
            if p is not None:
                p.model, p.names = model, names
                p.cfg = {"thr": dict(thr), "imgsz": imgsz, "contain": contain, "min_frames": min_frames}
                with p.lock:
                    s, evs = dict(p.stats), list(p.events)
                    p.events.clear()
                kpi(s)
                for k, vt, c in evs:
                    add_log("webcam", k, vt, c, toast=True)
                if evs:
                    show_log(log_slot)
            time.sleep(0.5)

    else:  # Kamera HP lewat scrcpy: tangkap jendela scrcpy di layar (Windows)
        try:
            import mss
            import pygetwindow as gw
        except ImportError:
            st.error("Jalankan: `pip install mss pygetwindow`, lalu restart Streamlit.")
            return
        try:
            import ctypes
            ctypes.windll.shcore.SetProcessDpiAwareness(2)
        except Exception:
            pass
        st.info(
            "Redmi 9C umumnya Android 10/11, jadi pakai mirror layar (mode kamera langsung scrcpy butuh Android 12). "
            "Di terminal lain jalankan:\n\n"
            "`scrcpy --no-audio --max-size=1024 --window-title=scrcpy-hp --window-borderless`\n\n"
            "lalu buka aplikasi Kamera di HP. Jendela scrcpy harus terlihat penuh di layar "
            "(tidak diminimalkan dan tidak tertutup jendela lain)."
        )
        title = st.text_input("Judul jendela scrcpy", "scrcpy-hp")
        frame_skip = st.slider("Proses tiap N frame (scrcpy)", 1, 6, 3)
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
            pipe, n = Pipeline(model, names, thr, imgsz, contain, min_frames), 0
            region = {"left": win.left, "top": win.top, "width": win.width, "height": win.height}
            with mss.mss() as sct:
                while True:
                    if n % 30 == 0:
                        try:
                            region = {"left": win.left, "top": win.top, "width": win.width, "height": win.height}
                        except Exception:
                            pass
                    n += 1
                    if n % frame_skip != 0:
                        time.sleep(0.01)
                        continue
                    frame = cv2.cvtColor(np.array(sct.grab(region)), cv2.COLOR_BGRA2BGR)
                    dets, ents, new = pipe.run(frame)
                    kpi(stats_of(ents))
                    for k, vt, c in new:
                        add_log("scrcpy", k, vt, c, toast=True)
                    feed.image(to_ui_rgb(draw(frame, dets, ents)), channels="RGB", use_container_width=True)
                    time.sleep(0.01)

    show_log(log_slot)
    if st.session_state.log:
        df = pd.DataFrame(st.session_state.log)
        st.download_button("Unduh log CSV", df.to_csv(index=False), "pelanggaran_apd.csv", "text/csv")


if __name__ == "__main__":
    main()