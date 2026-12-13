"""PPE violation logic: person-level compliance checking, alarm stabilization
(consecutive frames + per-track cooldown), CSV logging, Telegram webhook.

Unit-testable: no cv2 / ultralytics imports here.
"""
from __future__ import annotations

import csv
import logging
import time
import urllib.request
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import yaml

logger = logging.getLogger(__name__)

BBox = tuple[float, float, float, float]  # x1, y1, x2, y2


# ---------------------------------------------------------------- geometry
def bbox_iou(a: BBox, b: BBox) -> float:
    """IoU of two xyxy boxes."""
    x1 = max(a[0], b[0]); y1 = max(a[1], b[1])
    x2 = min(a[2], b[2]); y2 = min(a[3], b[3])
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    area_a = (a[2] - a[0]) * (a[3] - a[1])
    area_b = (b[2] - b[0]) * (b[3] - b[1])
    return inter / (area_a + area_b - inter + 1e-9)


def center_in_bbox(inner: BBox, outer: BBox) -> bool:
    """True if center of inner box lies inside outer box."""
    cx = (inner[0] + inner[2]) / 2.0
    cy = (inner[1] + inner[3]) / 2.0
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def vertical_region(person: BBox, region: str) -> BBox:
    """Split person bbox vertically: head/top third, torso/middle, legs/bottom."""
    x1, y1, x2, y2 = person
    h = y2 - y1
    if region == "head":
        return (x1, y1, x2, y1 + h / 3.0)
    if region == "torso":
        return (x1, y1 + h / 3.0, x2, y1 + 2.0 * h / 3.0)
    if region == "legs":
        return (x1, y1 + 2.0 * h / 3.0, x2, y2)
    raise ValueError(f"Region tidak dikenal: {region}")


# ---------------------------------------------------------------- data model
@dataclass
class Detection:
    cls_id: int
    label: str
    conf: float
    bbox: BBox
    track_id: Optional[int] = None


@dataclass
class ViolationEvent:
    timestamp: str
    track_id: int
    violation_type: str
    confidence: float
    snapshot_path: str = ""


@dataclass
class _TrackState:
    consecutive: dict[str, int] = field(default_factory=dict)
    last_alert: dict[str, float] = field(default_factory=dict)


# ---------------------------------------------------------------- validator
class PPEValidator:
    """Checks whether each tracked person complies with zone PPE rules."""

    def __init__(self, rules_path: str | Path, clock=time.monotonic):
        cfg = yaml.safe_load(Path(rules_path).read_text())
        self.zones: dict[str, dict] = cfg["zones"]
        self.negative_labels: dict[str, str] = cfg.get("negative_labels", {})
        self.region_policy: dict[str, str] = cfg.get("region_policy", {})
        self.min_iou: float = float(cfg.get("min_iou", 0.05))
        self.min_consecutive: int = int(cfg.get("min_consecutive_frames", 5))
        self.cooldown: float = float(cfg.get("cooldown_seconds", 10.0))
        self._tracks: dict[int, _TrackState] = {}
        self._clock = clock

    # -- helpers ---------------------------------------------------------
    def _state(self, track_id: int) -> _TrackState:
        return self._tracks.setdefault(track_id, _TrackState())

    def _item_worn(self, item: str, person: BBox,
                   detections: list[Detection]) -> tuple[bool, float]:
        """True if a positive detection of `item` is spatially tied to person."""
        region_name = self.region_policy.get(item, "head")
        region = vertical_region(person, region_name)
        best_conf = 0.0
        for det in detections:
            if det.label != item:
                continue
            tied = (center_in_bbox(det.bbox, region)
                    or bbox_iou(det.bbox, region) >= self.min_iou)
            if tied:
                best_conf = max(best_conf, det.conf)
        return best_conf > 0.0, best_conf

    def _explicit_violation(self, item: str, person: BBox,
                            detections: list[Detection]) -> tuple[bool, float]:
        """True if the negative counterpart (e.g. no_helmet) is on this person."""
        neg = self.negative_labels.get(item)
        if neg is None:
            return False, 0.0
        region_name = self.region_policy.get(item, "head")
        region = vertical_region(person, region_name)
        best_conf = 0.0
        for det in detections:
            if det.label != neg:
                continue
            if center_in_bbox(det.bbox, region) or bbox_iou(det.bbox, region) >= self.min_iou:
                best_conf = max(best_conf, det.conf)
        return best_conf > 0.0, best_conf

    # -- main API ---------------------------------------------------------
    def check_person(self, person: Detection, detections: list[Detection],
                     zone: str = "default") -> list[str]:
        """Return list of active violation labels for one person (no filtering)."""
        required = self.zones.get(zone, self.zones.get("default", {})).get("required", [])
        violations = []
        for item in required:
            worn, _ = self._item_worn(item, person.bbox, detections)
            explicit, _ = self._explicit_violation(item, person.bbox, detections)
            if explicit:
                violations.append(self.negative_labels[item])
            elif not worn:
                violations.append(f"missing_{item}")
        return violations

    def update(self, detections: list[Detection], zone: str = "default",
               frame_time: Optional[float] = None) -> list[ViolationEvent]:
        """Feed one frame; returns ViolationEvents that pass stability filters.

        - Person must be missing/violating the same item for `min_consecutive`
          consecutive frames.
        - Each (track, violation_type) is then alerted once per `cooldown`.
        - Untracked persons (track_id None) get an ephemeral id so the same
          logic still applies.
        """
        now = frame_time if frame_time is not None else self._clock()
        events: list[ViolationEvent] = []
        persons = [d for d in detections if d.label == "person"]
        non_person = [d for d in detections if d.label != "person"]

        for person in persons:
            tid = person.track_id if person.track_id is not None else -id(person)
            state = self._state(tid)
            active = self.check_person(person, non_person, zone)

            for v in active:
                state.consecutive[v] = state.consecutive.get(v, 0) + 1
                if state.consecutive[v] < self.min_consecutive:
                    continue
                last = state.last_alert.get(v)
                if last is not None and (now - last) < self.cooldown:
                    continue
                state.last_alert[v] = now
                events.append(ViolationEvent(
                    timestamp=datetime.now().isoformat(timespec="seconds"),
                    track_id=tid,
                    violation_type=v,
                    confidence=person.conf,
                ))
            # reset counters for violations no longer active
            for v in list(state.consecutive):
                if v not in active:
                    del state.consecutive[v]
        return events


# ---------------------------------------------------------------- logging
class ViolationLogger:
    """Append violation events to CSV."""

    HEADER = ["timestamp", "track_id", "violation_type", "confidence", "snapshot_path"]

    def __init__(self, csv_path: str | Path):
        self.path = Path(csv_path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        if not self.path.exists():
            with self.path.open("w", newline="") as f:
                csv.writer(f).writerow(self.HEADER)

    def log(self, event: ViolationEvent) -> None:
        with self.path.open("a", newline="") as f:
            csv.writer(f).writerow([
                event.timestamp, event.track_id, event.violation_type,
                f"{event.confidence:.3f}", event.snapshot_path,
            ])


class TelegramNotifier:
    """Optional Telegram bot notification via plain HTTPS (no extra deps)."""

    def __init__(self, token: str, chat_id: str, enabled: bool = False):
        self.token, self.chat_id, self.enabled = token, chat_id, enabled
        if enabled:
            logger.info("Telegram notifier aktif (chat_id=%s)", chat_id)

    def send(self, message: str) -> None:
        if not self.enabled:
            return
        url = f"https://api.telegram.org/bot{self.token}/sendMessage"
        data = urllib.parse.urlencode({
            "chat_id": self.chat_id, "text": message}).encode()
        try:
            urllib.request.urlopen(url, data=data, timeout=5)
        except Exception as exc:  # noqa: BLE001 - network errors must not crash pipeline
            logger.warning("Telegram gagal: %s", exc)