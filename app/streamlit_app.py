"""APD Monitoring Dashboard (Streamlit + YOLOv8, 7 kelas).

Kelas model : person, helmet, mask, vest, no_helmet, no_mask, no_vest
Jalankan    : streamlit run app/streamlit_app.py
Paket opsional untuk webcam dan video yang bisa diputar di browser:
    pip install streamlit-webrtc imageio-ffmpeg
Kamera HP lewat scrcpy (Windows):
    pip install mss pygetwindow
"""
from __future__ import annotations

import asyncio
import collections
import shutil
import subprocess
import sys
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

if sys.platform.startswith("win"):
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass

try:
    import av
    from streamlit_webrtc import RTCConfiguration, VideoProcessorBase, webrtc_streamer

    WEBRTC_OK = True
    RTC_CONFIG = RTCConfiguration({"iceServers": [{"urls": ["stun:stun.l.google.com:19302"]}]})
except ImportError:
    WEBRTC_OK = False
    VideoProcessorBase = object  # type: ignore[assignment,misc]

st.set_page_config(
    layout="wide",
    page_title="APD Safety Command Center",
    page_icon="🦺",
    initial_sidebar_state="expanded",
)

# ------------------------------------------------------------------ styling ----
CUSTOM_CSS = """
<style>
    /* Rapikan ruang kosong atas Streamlit */
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 2rem;
    }
    /* Header Banner */
    .dashboard-header {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1.1rem 1.5rem;
        margin-bottom: 1.25rem;
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .dashboard-title {
        color: #f8fafc;
        font-size: 1.45rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.02em;
    }
    .dashboard-sub {
        color: #94a3b8;
        font-size: 0.85rem;
        margin: 0.2rem 0 0 0;
    }
    .status-pill {
        background: rgba(16, 185, 129, 0.15);
        color: #34d399;
        border: 1px solid rgba(16, 185, 129, 0.35);
        padding: 0.35rem 0.85rem;
        border-radius: 999px;
        font-size: 0.8rem;
        font-weight: 600;
        font-family: monospace;
    }
    /* Kartu KPI */
    .kpi-card {
        background-color: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        padding: 0.85rem 1rem;
        border-left: 4px solid #64748b;
        box-shadow: 0 2px 6px rgba(0,0,0,0.15);
    }
    .kpi-card.blue { border-left-color: #38bdf8; }
    .kpi-card.green { border-left-color: #10b981; }
    .kpi-card.red { border-left-color: #ef4444; }
    .kpi-card.amber { border-left-color: #f59e0b; }
    .kpi-label {
        color: #94a3b8;
        font-size: 0.78rem;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-bottom: 0.25rem;
    }
    .kpi-value {
        color: #f8fafc;
        font-size: 1.65rem;
        font-weight: 700;
        line-height: 1.1;
    }
    .kpi-card.red .kpi-value { color: #fca5a5; }
    .kpi-card.green .kpi-value { color: #6ee7b7; }
    /* Section Card Header */
    .panel-title {
        font-size: 1.05rem;
        font-weight: 600;
        margin-bottom: 0.6rem;
        display: flex;
        align-items: center;
        gap: 0.4rem;
    }
</style>
"""
st.markdown(CUSTOM_CSS, unsafe_allow_html=True)

DEFAULT_WEIGHTS = "models/best.pt"
EXPECTED = {"person", "helmet", "mask", "vest", "no_helmet", "no_mask", "no_vest"}
VIOL = ("no_helmet", "no_mask", "no_vest")
ASSIGN_MIN = 0.5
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
        out.append({
            "cls": names.get(c, str(c)),
            "conf": float(b.conf[0]),
            "box": tuple(float(v) for v in b.xyxy[0].tolist()),
            "tid": int(b.id[0]) if b.id is not None else None,
        })
    return out


def containment(inner: tuple, outer: tuple) -> float:
    """Bagian luas kotak `inner` yang berada di dalam kotak `outer` (0..1)."""
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    inter = max(0.0, ix2 - ix1) * max(0.0, iy2 - iy1)
    area = max(1e-9, (inner[2] - inner[0]) * (inner[3] - inner[1]))
    return inter / area


def analyze(dets: list[dict]) -> list[dict]:
    """Kelompokkan deteksi jadi 'entitas pekerja'."""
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
    return {
        "workers": len(ents),
        "ok": len(ents) - len(bad),
        "bad": len(bad),
        **{v: sum(1 for e in ents if v in e["viols"]) for v in VIOL},
    }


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
    """Hijau = orang patuh, merah = orang/objek pelanggaran, oranye = APD terpasang."""
    out = frame.copy()
    persons = [d for d in dets if d["cls"] == "person"]
    for d, e in zip(persons, ents[: len(persons)]):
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
        cv2.putText(
            out,
            f"{d['cls']} {d['conf']:.2f}",
            (x1, min(out.shape[0] - 4, y2 + 14)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
        )
    return out


# ------------------------------------------------------------------- state ----
VIOL_BADGE = {
    "no_helmet": "🪖 Tanpa Helm",
    "no_mask": "😷 Tanpa Masker",
    "no_vest": "🦺 Tanpa Rompi",
}


def add_log(source: str, key, vtype: str, conf: float, notify: bool = True) -> None:
    st.session_state.log.append({
        "Waktu": datetime.now().strftime("%H:%M:%S"),
        "Sumber": source.upper(),
        "ID": str(key),
        "Pelanggaran": VIOL_BADGE.get(vtype, vtype),
        "Confidence": round(conf, 2),
    })
    if notify:
        st.toast(f"{VIOL_BADGE.get(vtype, vtype)} terdeteksi (ID {key})", icon="🚨")


def show_log(slot) -> None:
    if st.session_state.log:
        df = pd.DataFrame(st.session_state.log[::-1][:200])
        slot.dataframe(
            df,
            use_container_width=True,
            hide_index=True,
            height=410,
            column_config={
                "Waktu": st.column_config.TextColumn("Waktu", width="small"),
                "Sumber": st.column_config.TextColumn("Sumber", width="small"),
                "ID": st.column_config.TextColumn("ID", width="small"),
                "Pelanggaran": st.column_config.TextColumn("Jenis Pelanggaran", width="medium"),
                "Confidence": st.column_config.ProgressColumn(
                    "Confidence",
                    min_value=0.0,
                    max_value=1.0,
                    format="%.2f",
                ),
            },
        )
    else:
        slot.container(border=True).markdown(
            "<div style='text-align:center; padding: 3.5rem 1rem; color:#94a3b8;'>"
            "<div style='font-size:2rem; margin-bottom:0.5rem;'>🛡️</div>"
            "<b>Belum ada pelanggaran tercatat</b><br>"
            "<span style='font-size:0.85rem;'>Area terpantau aman atau deteksi belum dijalankan.</span>"
            "</div>",
            unsafe_allow_html=True,
        )


def make_kpis():
    cols = st.columns(6)
    slots = [c.empty() for c in cols]

    def render(s: dict) -> None:
        rate = (100 * s["ok"] / s["workers"]) if s["workers"] else None
        pct_str = f"{rate:.0f}%" if rate is not None else "—"
        rate_theme = "green" if (rate is None or rate >= 80) else ("amber" if rate >= 50 else "red")

        cards = [
            ("Total Pekerja", s["workers"], "blue"),
            ("Pekerja Patuh", s["ok"], "green"),
            ("Tanpa Helm", s["no_helmet"], "red" if s["no_helmet"] else "blue"),
            ("Tanpa Masker", s["no_mask"], "red" if s["no_mask"] else "blue"),
            ("Tanpa Rompi", s["no_vest"], "red" if s["no_vest"] else "blue"),
            ("Tingkat Kepatuhan", pct_str, rate_theme),
        ]
        for slot, (label, val, theme) in zip(slots, cards):
            slot.markdown(
                f"""
                <div class="kpi-card {theme}">
                    <div class="kpi-label">{label}</div>
                    <div class="kpi-value">{val}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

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
    r = subprocess.run(
        [exe, "-y", "-i", str(src), "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-an", str(dst)],
        capture_output=True,
    )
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
    stab, prog, i = Stabilizer(min_frames), st.progress(0.0, text="Memproses frame video..."), 0
    workers = set()
    while True:
        ok, frame = cap.read()
        if not ok:
            break
        res = model.track(
            frame, conf=conf, iou=iou, imgsz=imgsz, persist=i > 0, tracker="bytetrack.yaml", verbose=False
        )[0]
        dets = parse(res, names)
        ents = analyze(dets)
        for e in ents:
            workers.add(e["tid"] if e["tid"] is not None else f"i{i}-{e['idx']}")
        new_viols = stab.update(ents)
        for key, vt, c in new_viols:
            add_log("video", key, vt, c, notify=False)
        ann = draw(frame, dets, ents)
        writer.write(ann)
        if i % 3 == 0:
            kpi(stats_of(ents))
            feed.image(cv2.cvtColor(ann, cv2.COLOR_BGR2RGB), channels="RGB", use_container_width=True)
        i += 1
        pct = min(1.0, i / total)
        prog.progress(pct, text=f"Memproses video: {i}/{total} frame ({pct*100:.0f}%)")
    cap.release()
    writer.release()
    prog.empty()
    final = out_dir / "annotated.mp4"
    playable = to_h264(raw, final)
    if not playable:
        shutil.copy2(raw, final)
    return {
        "out": str(final),
        "playable": playable,
        "frames": i,
        "unique_workers": len(workers),
        "violators": len({k for k, _ in stab.logged}),
        "per_type": {v: len({k for k, t in stab.logged if t == v}) for v in VIOL},
    }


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
        res = self.model.track(
            img, conf=self.conf, iou=self.iou, imgsz=self.imgsz,
            persist=not self.first, tracker="bytetrack.yaml", verbose=False
        )[0]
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

    # --- SIDEBAR ---
    with st.sidebar:
        st.markdown("### ⚙️ Panel Kontrol")
        source = st.radio(
            "Sumber Input",
            ["Upload Gambar", "Upload Video", "Webcam", "Kamera HP (scrcpy)"],
            index=0,
        )

        with st.expander("🧠 Model & Bobot", expanded=True):
            weights_txt = st.text_input("Path weights (.pt)", DEFAULT_WEIGHTS)
            up = st.file_uploader("Atau unggah file .pt", type=["pt"])

        with st.expander("🎚️ Parameter Deteksi", expanded=True):
            conf = st.slider("Confidence Threshold", 0.0, 1.0, 0.50, 0.05)
            iou = st.slider("IoU NMS", 0.1, 0.9, 0.50, 0.05)
            imgsz = st.selectbox("Ukuran Gambar (imgsz)", [416, 512, 640, 960], index=2)
            min_frames = st.slider(
                "Persistensi Pelanggaran (Frame)",
                1,
                15,
                5,
                help="Berlaku untuk video & kamera live guna mencegah false alarm.",
            )

        with st.expander("🔌 Status Lingkungan", expanded=False):
            st.caption(f"{'✅' if WEBRTC_OK else '⚠️'} `streamlit-webrtc` (Webcam)")
            try:
                import mss, pygetwindow  # noqa: F401
                scrcpy_ok = True
            except ImportError:
                scrcpy_ok = False
            st.caption(f"{'✅' if scrcpy_ok else '⚠️'} `mss & pygetwindow` (scrcpy)")
            ffmpeg_ok = shutil.which("ffmpeg") is not None
            st.caption(f"{'✅' if ffmpeg_ok else '⚠️'} `ffmpeg` (Konversi H.264)")

    # --- VALIDASI MODEL ---
    if up is not None:
        tmp = Path(tempfile.gettempdir()) / f"upload_{up.name}"
        tmp.write_bytes(up.getvalue())
        weights = tmp
    else:
        weights = resolve(weights_txt)

    if weights is None:
        st.error(f"Weights tidak ditemukan: `{weights_txt}`. Periksa path di sidebar.")
        return

    model, names = load_model(str(weights))

    # --- TOP HEADER BANNER ---
    st.markdown(
        f"""
        <div class="dashboard-header">
            <div>
                <div class="dashboard-title">🦺 APD Safety Monitoring Command Center</div>
                <div class="dashboard-sub">Deteksi Kepatuhan K3 Real-Time · Helm, Masker & Rompi Keselamatan</div>
            </div>
            <div class="status-pill">● ACTIVE · {weights.name} · {source}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    missing = EXPECTED - set(names.values())
    if missing:
        st.warning(f"Kelas berikut tidak ada di model: `{sorted(missing)}`. Pastikan file weights sesuai.")

    # --- KPI ROW ---
    kpi = make_kpis()
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    # --- MAIN SPLIT WORKSPACE (LIVE FEED KIRI | LOG PELANGGARAN KANAN) ---
    col_feed, col_log = st.columns([7, 5], gap="large")

    with col_log:
        hdr_l, hdr_r = st.columns([3, 2])
        with hdr_l:
            st.markdown('<div class="panel-title">🚨 Log Pelanggaran Real-Time</div>', unsafe_allow_html=True)
        with hdr_r:
            if st.button("🗑️ Bersihkan Log", use_container_width=True):
                st.session_state.log = []
                st.rerun()

        log_slot = st.empty()
        download_slot = st.empty()

    with col_feed:
        st.markdown(f'<div class="panel-title">📹 Pemantauan Visual — {source}</div>', unsafe_allow_html=True)

        if source == "Upload Gambar":
            file = st.file_uploader("Unggah foto area kerja [JPG - JPEG - PNG - WEBP]", type=["jpg", "jpeg", "png", "webp"])
            feed = st.empty()
            if file:
                img = cv2.imdecode(np.frombuffer(file.getvalue(), dtype="uint8"), cv2.IMREAD_COLOR)
                if img is None:
                    st.error("Gambar tidak bisa dibaca.")
                else:
                    res = model.predict(img, conf=conf, iou=iou, imgsz=imgsz, verbose=False)[0]
                    dets = parse(res, names)
                    ents = analyze(dets)
                    s = stats_of(ents)
                    kpi(s)
                    feed.image(
                        cv2.cvtColor(draw(img, dets, ents), cv2.COLOR_BGR2RGB),
                        channels="RGB",
                        use_container_width=True,
                    )
                    key = (file.name, file.size, str(weights), conf, iou, imgsz)
                    if st.session_state.get("image_key") != key:
                        st.session_state["image_key"] = key
                        for k, vt, c in Stabilizer(1).update(ents):
                            add_log("gambar", k, vt, c)
                    if s["bad"]:
                        st.error(
                            f"⚠️ Ditemukan {s['bad']} dari {s['workers']} pekerja melanggar: "
                            + ", ".join(f"{v} ({s[v]}x)" for v in VIOL if s[v])
                        )
                    else:
                        st.success(
                            "✅ Seluruh pekerja terdeteksi patuh APD."
                            if s["workers"]
                            else "ℹ️ Tidak ada pekerja terdeteksi pada gambar."
                        )
            else:
                feed.container(border=True).markdown(
                    "<div style='text-align:center; padding: 4rem 1rem; color:#94a3b8;'>"
                    "Silakan unggah gambar di atas untuk memulai analisis deteksi APD."
                    "</div>",
                    unsafe_allow_html=True,
                )

        elif source == "Upload Video":
            file = st.file_uploader("Unggah rekaman video (MP4/AVI/MOV)", type=["mp4", "avi", "mov"])
            feed = st.empty()
            if file:
                key = (file.name, file.size, str(weights), conf, iou, imgsz, min_frames)
                if st.session_state.get("video_key") != key:
                    out_dir = Path(tempfile.mkdtemp())
                    src = out_dir / Path(file.name).name
                    src.write_bytes(file.getvalue())
                    st.session_state.log = []
                    try:
                        st.session_state["video_result"] = process_video(
                            model, names, src, out_dir, conf, iou, imgsz, min_frames, kpi, feed
                        )
                    except RuntimeError as exc:
                        st.error(str(exc))
                        return
                    st.session_state["video_key"] = key

                r = st.session_state["video_result"]
                feed.empty()
                st.success(
                    f"✅ Selesai: **{r['frames']}** frame · **{r['unique_workers']}** pekerja unik · "
                    f"**{r['violators']}** melanggar ({', '.join(f'{v}: {n}' for v, n in r['per_type'].items())})"
                )
                if r["playable"]:
                    st.video(r["out"])
                else:
                    st.warning(
                        "FFmpeg tidak ditemukan sehingga video tidak dapat diputar langsung di browser. "
                        "Gunakan tombol unduh di bawah atau instal `imageio-ffmpeg`."
                    )
                st.download_button(
                    "⬇️ Unduh Video Hasil Deteksi (.mp4)",
                    Path(r["out"]).read_bytes(),
                    "annotated_apd.mp4",
                    "video/mp4",
                    use_container_width=True,
                )

        elif source == "Webcam":
            if not WEBRTC_OK:
                st.error("Paket `streamlit-webrtc` belum terpasang. Jalankan `pip install streamlit-webrtc` lalu restart.")
            else:
                st.caption("Klik **START** pada pemutar di bawah dan izinkan akses kamera browser.")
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
                        p.conf, p.iou, p.imgsz, p.min_frames = conf, iou, imgsz, min_frames
                        with p.lock:
                            s, evs = dict(p.stats), list(p.events)
                            p.events.clear()
                        kpi(s)
                        for k, vt, c in evs:
                            add_log("webcam", k, vt, c, notify=False)
                        if evs:
                            show_log(log_slot)
                    time.sleep(0.4)

        else:  # Kamera HP lewat scrcpy
            try:
                import mss
                import pygetwindow as gw
            except ImportError:
                st.error("Jalankan `pip install mss pygetwindow` lalu restart Streamlit.")
                show_log(log_slot)
                return

            try:
                import ctypes
                ctypes.windll.shcore.SetProcessDpiAwareness(2)
            except Exception:
                pass

            with st.expander("📋 Panduan Perintah Terminal scrcpy", expanded=False):
                st.markdown(
                    "- **Kamera langsung (Android 12+, scrcpy 2.2+):**\n"
                    "  `scrcpy --video-source=camera --camera-facing=back --no-audio --window-title=scrcpy-hp --window-borderless`\n"
                    "- **Mirror layar HP (buka aplikasi Kamera):**\n"
                    "  `scrcpy --no-audio --max-size=1024 --window-title=scrcpy-hp --window-borderless`\n\n"
                    "*Pastikan jendela scrcpy tidak diminimalkan atau tertutup jendela lain.*"
                )

            c_win, c_btn = st.columns([3, 2], vertical_alignment="bottom")
            with c_win:
                title = st.text_input("Judul Jendela scrcpy", "scrcpy-hp")
            with c_btn:
                run = st.toggle("▶️ Aktifkan Stream Kamera HP", value=False)

            feed = st.empty()
            if run:
                wins = gw.getWindowsWithTitle(title)
                if not wins:
                    st.error(f"Jendela `{title}` tidak ditemukan. Pastikan scrcpy sudah berjalan.")
                else:
                    win = wins[0]
                    if win.isMinimized or win.width <= 0 or win.height <= 0:
                        st.error("Jendela scrcpy diminimalkan. Tampilkan jendela di layar lalu aktifkan ulang.")
                    else:
                        stab, n = Stabilizer(min_frames), 0
                        region = {"left": win.left, "top": win.top, "width": win.width, "height": win.height}
                        try:
                            with mss.mss() as sct:
                                while True:
                                    if n % 30 == 0:
                                        try:
                                            if win.isMinimized or win.width <= 0 or win.height <= 0:
                                                break
                                            region = {
                                                "left": win.left,
                                                "top": win.top,
                                                "width": win.width,
                                                "height": win.height,
                                            }
                                        except Exception:
                                            break
                                    raw_grab = np.array(sct.grab(region))
                                    if raw_grab.size == 0:
                                        break
                                    frame = cv2.cvtColor(raw_grab, cv2.COLOR_BGRA2BGR)
                                    res = model.track(
                                        frame, conf=conf, iou=iou, imgsz=imgsz,
                                        persist=n > 0, tracker="bytetrack.yaml", verbose=False
                                    )[0]
                                    n += 1
                                    dets = parse(res, names)
                                    ents = analyze(dets)
                                    new = stab.update(ents)
                                    for k, vt, c in new:
                                        add_log("scrcpy", k, vt, c, notify=False)
                                    if n % 2 == 0:
                                        kpi(stats_of(ents))
                                        feed.image(
                                            cv2.cvtColor(draw(frame, dets, ents), cv2.COLOR_BGR2RGB),
                                            channels="RGB",
                                            use_container_width=True,
                                        )
                                    time.sleep(0.01)
                        except (ConnectionResetError, BrokenPipeError):
                            pass
            else:
                feed.container(border=True).markdown(
                    "<div style='text-align:center; padding: 4rem 1rem; color:#94a3b8;'>"
                    "Aktifkan toggle <b>Aktifkan Stream Kamera HP</b> di atas setelah jendela <code>scrcpy-hp</code> terbuka."
                    "</div>",
                    unsafe_allow_html=True,
                )

    # --- RENDER LOG AKHIR & TOMBOL UNDUH CSV ---
    show_log(log_slot)
    if st.session_state.log:
        df = pd.DataFrame(st.session_state.log)
        download_slot.download_button(
            "📥 Ekspor Laporan Pelanggaran (.CSV)",
            df.to_csv(index=False),
            f"laporan_apd_{datetime.now().strftime('%Y%m%d_%H%M%S')}.csv",
            "text/csv",
            use_container_width=True,
        )


if __name__ == "__main__":
    main()