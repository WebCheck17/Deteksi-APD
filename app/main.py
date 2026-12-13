"""Backend FastAPI deteksi APD 7 kelas (YOLOv8m) via webcam, upload gambar, dan upload video.

Struktur : main.py, apd_logic.py, templates/index.html (satu folder)
Jalankan : uvicorn main:app --host 127.0.0.1 --port 8000      lalu buka http://127.0.0.1:8000
Paket    : pip install fastapi uvicorn python-multipart ultralytics opencv-python numpy
Weights  : environment APD_WEIGHTS, default models/best.pt (fallback best.pt)
Endpoint : /                      halaman web
           /cameras               daftar indeks kamera yang tersedia
           /video_feed/webcam     stream MJPEG dari kamera terpilih (?camera_index=0)
           /detect_image          unggah gambar, balasannya JPEG hasil deteksi + stats + pelanggaran
           /upload_video          unggah video, balasannya session_id
           /video_feed/upload     stream MJPEG video yang diunggah (?session_id=...)
           /stats                 JSON: KPI frame terakhir dan log pelanggaran
           /reset_log             reset status & log pelanggaran
"""
from __future__ import annotations

import asyncio
import base64
import collections
import os
import platform
import shutil
import sys
import threading
import uuid
from datetime import datetime
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from fastapi import FastAPI, File, HTTPException, Query, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse, StreamingResponse

from apd_logic import DEFAULT_THR, EXPECTED, Pipeline, draw, stats_of

if sys.platform.startswith("win"):
    try:
        asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
    except Exception:
        pass

BASE = Path(__file__).resolve().parent
WEIGHTS = os.environ.get("APD_WEIGHTS", "models/best.pt")
IMGSZ = int(os.environ.get("APD_IMGSZ", "640"))
MIN_FRAMES = int(os.environ.get("APD_MIN_FRAMES", "5"))  # pelanggaran dicatat setelah N frame berturut-turut
MAX_WIDTH = int(os.environ.get("APD_MAX_WIDTH", "960"))  # perkecil frame lebar agar lebih ringan
DEFAULT_CAMERA = int(os.environ.get("APD_CAMERA", "0"))
MAX_CAMERA_SCAN = int(os.environ.get("APD_MAX_CAMS", "6"))
UPLOAD_DIR = BASE / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)
IMAGE_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
VIDEO_EXT = {".mp4", ".avi", ".mov", ".mkv", ".webm"}
FRAME_HEAD = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"

app = FastAPI(title="APD Monitoring")
video_sessions: dict[str, Path] = {}


# ---------------------------------------------------------------- model ----
@lru_cache(maxsize=1)
def get_model():
    """Muat bobot sekali saat pertama kali dipakai."""
    from ultralytics import YOLO

    tried = []
    for cand in (WEIGHTS, "best.pt"):
        p = Path(cand)
        for c in ([p] if p.is_absolute() else [Path.cwd() / p, BASE / p, BASE.parent / p]):
            tried.append(str(c))
            if c.exists():
                model = YOLO(str(c))
                names = {int(k): str(v) for k, v in model.names.items()}
                missing = EXPECTED - set(names.values())
                if missing:
                    print(f"PERINGATAN: kelas tidak ada di model: {sorted(missing)}")
                print(f"Model dimuat: {c}")
                return model, names
    raise RuntimeError(
        "Weights tidak ditemukan. Dicari di:\n  "
        + "\n  ".join(tried)
        + "\nAtur lewat environment APD_WEIGHTS."
    )


def open_camera(index: int):
    cap = (
        cv2.VideoCapture(index, cv2.CAP_DSHOW)
        if platform.system() == "Windows"
        else cv2.VideoCapture(index)
    )
    if not cap.isOpened():
        cap.release()
        return None
    ok, _ = cap.read()
    if not ok:
        cap.release()
        return None
    return cap


def scan_cameras(max_idx: int = MAX_CAMERA_SCAN) -> list[dict]:
    found = []
    for idx in range(max_idx):
        cap = open_camera(idx)
        if cap is not None:
            w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
            h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
            cap.release()
            found.append({
                "index": idx,
                "label": f"Kamera #{idx}" + (f" ({w}x{h})" if w and h else ""),
            })
    return found


# ----------------------------------------------------------- status live ----
class Live:
    """Status terakhir yang dibaca halaman web lewat /stats."""

    def __init__(self) -> None:
        self.lock = threading.Lock()
        self.reset()

    def reset(self) -> None:
        with self.lock:
            self.source = "-"
            self.stats = {"workers": 0, "ok": 0, "bad": 0, "no_helmet": 0, "no_mask": 0, "no_vest": 0}
            self.log: collections.deque = collections.deque(maxlen=200)
            self.total = 0

    def update(self, source: str, stats: dict, events: list[tuple]) -> None:
        with self.lock:
            self.source, self.stats = source, stats
            for key, vt, conf in events:
                self.total += 1
                self.log.appendleft({
                    "waktu": datetime.now().strftime("%H:%M:%S"),
                    "sumber": source,
                    "id": str(key),
                    "pelanggaran": vt,
                    "confidence": round(conf, 2),
                })

    def snapshot(self) -> dict:
        with self.lock:
            return {
                "source": self.source,
                "stats": dict(self.stats),
                "total_violations": self.total,
                "log": list(self.log)[:50],
            }


LIVE = Live()


# ---------------------------------------------------------------- stream ----
def shrink(frame):
    h, w = frame.shape[:2]
    if w <= MAX_WIDTH:
        return frame
    return cv2.resize(frame, (MAX_WIDTH, int(h * MAX_WIDTH / w)), interpolation=cv2.INTER_AREA)


def mjpeg(frames, source: str):
    """Jalankan pipeline pada tiap frame dan keluarkan potongan multipart JPEG."""
    model, names = get_model()
    pipe = Pipeline(model, names, DEFAULT_THR, IMGSZ, contain_on=True, min_frames=MIN_FRAMES, track=True)
    try:
        for frame in frames:
            frame = shrink(frame)
            dets, ents, new = pipe.run(frame)
            LIVE.update(source, stats_of(ents), new)
            ok, buf = cv2.imencode(".jpg", draw(frame, dets, ents), [cv2.IMWRITE_JPEG_QUALITY, 80])
            if ok:
                yield FRAME_HEAD + buf.tobytes() + b"\r\n"
    except (ConnectionResetError, BrokenPipeError, GeneratorExit):
        pass


def capture_frames(cap, on_close=None):
    """Baca frame dari cv2.VideoCapture; selalu dilepas saat stream selesai atau putus."""
    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            yield frame
    finally:
        cap.release()
        if on_close:
            on_close()


# ---------------------------------------------------------------- halaman ----
@app.get("/", response_class=HTMLResponse)
async def read_root():
    page = BASE / "templates" / "index.html"
    if not page.exists():
        return HTMLResponse("<h1>templates/index.html tidak ditemukan</h1>", status_code=404)
    return FileResponse(page)


@app.get("/cameras")
def list_cameras():
    cams = scan_cameras()
    return JSONResponse({
        "default": DEFAULT_CAMERA,
        "cameras": cams,
    })


@app.get("/stats")
def stats():
    return JSONResponse(LIVE.snapshot())


@app.post("/reset_log")
def reset_log():
    LIVE.reset()
    return {"ok": True}


# ----------------------------------------------------------------- webcam ----
@app.get("/video_feed/webcam")
def video_feed_webcam(camera_index: int = Query(default=DEFAULT_CAMERA, ge=0, le=20)):
    cap = open_camera(camera_index)
    if cap is None:
        raise HTTPException(
            503,
            f"Kamera #{camera_index} tidak bisa dibuka (sedang dipakai aplikasi lain atau tidak tersedia).",
        )
    LIVE.reset()
    return StreamingResponse(
        mjpeg(capture_frames(cap), f"webcam#{camera_index}"),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


# ----------------------------------------------------------- image upload ----
@app.post("/detect_image")
async def detect_image(image_file: UploadFile = File(...)):
    ext = Path(image_file.filename or "").suffix.lower()
    if ext and ext not in IMAGE_EXT:
        raise HTTPException(400, f"Format gambar tidak didukung ({ext}). Pakai: {sorted(IMAGE_EXT)}")
    raw = await image_file.read()
    arr = np.frombuffer(raw, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise HTTPException(400, "Gambar tidak bisa dibaca.")

    frame = shrink(frame)
    model, names = get_model()
    pipe = Pipeline(model, names, DEFAULT_THR, IMGSZ, contain_on=True, min_frames=1, track=False)
    dets, ents, new = pipe.run(frame)
    st_now = stats_of(ents)
    LIVE.update("gambar", st_now, new)

    ok, buf = cv2.imencode(".jpg", draw(frame, dets, ents), [cv2.IMWRITE_JPEG_QUALITY, 85])
    if not ok:
        raise HTTPException(500, "Gagal mengkodekan hasil gambar.")

    b64 = base64.b64encode(buf.tobytes()).decode("ascii")
    return JSONResponse({
        "image_b64": b64,
        "stats": st_now,
        "events": [
            {"id": str(k), "pelanggaran": vt, "confidence": round(conf, 2)}
            for k, vt, conf in new
        ],
    })


# ----------------------------------------------------------- video upload ----
@app.post("/upload_video")
async def upload_video(video_file: UploadFile = File(...)):
    ext = Path(video_file.filename or "").suffix.lower()
    if ext not in VIDEO_EXT:
        raise HTTPException(400, f"Format video tidak didukung ({ext or 'tanpa ekstensi'}). Pakai: {sorted(VIDEO_EXT)}")
    session_id = uuid.uuid4().hex
    path = UPLOAD_DIR / f"{session_id}{ext}"
    with open(path, "wb") as buf:
        shutil.copyfileobj(video_file.file, buf)
    video_sessions[session_id] = path
    return JSONResponse({"session_id": session_id})


@app.get("/video_feed/upload")
def video_feed_upload(session_id: str):
    path = video_sessions.get(session_id)
    if path is None or not path.exists():
        raise HTTPException(404, "Video untuk sesi ini tidak ditemukan.")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        path.unlink(missing_ok=True)
        video_sessions.pop(session_id, None)
        raise HTTPException(400, "Video tidak bisa dibuka.")

    def cleanup() -> None:
        path.unlink(missing_ok=True)
        video_sessions.pop(session_id, None)

    LIVE.reset()
    return StreamingResponse(
        mjpeg(capture_frames(cap, cleanup), "video"),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )