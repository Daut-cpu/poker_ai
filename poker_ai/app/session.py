"""Assistant session: wires Screen Capture -> CV -> Game State -> Math/Strategy -> Chat."""
from __future__ import annotations

import threading
import time
from collections import deque
from pathlib import Path
from typing import Any, Callable, Optional

import numpy as np

from ..capture.screen import CaptureLoop, FrameQuality, Region, assess_quality
from ..chat.assistant import ChatAssistant
from ..state.tracker import StateTracker, TrackerConfig
from ..strategy.engine import EngineOptions, StrategyEngine
from ..strategy.opponents import OpponentModel
from ..vision.pipeline import VisionPipeline
from ..vision.profile import TableProfile

DEFAULT_PROFILE = Path(__file__).resolve().parents[1] / "profiles" / "simulator_6max"


class AssistantSession:
    def __init__(self, profile: TableProfile | None = None, llm: Any = None, engine_options: EngineOptions | None = None,
                 tracker_config: TrackerConfig | None = None):
        self.profile = profile
        if profile is None and (DEFAULT_PROFILE / "profile.json").exists():
            self.profile = TableProfile.load(DEFAULT_PROFILE)
        p = self.profile
        self.pipeline = VisionPipeline(p) if p else None
        self.tracker = StateTracker(tracker_config, table_size=p.table_size if p else 6, hero_seat=p.hero_seat if p else 0,
                                    big_blind=p.big_blind if p else 1.0, small_blind=p.small_blind if p else 0.5)
        self.opponents = OpponentModel()
        self.engine = StrategyEngine(self.opponents, engine_options)
        self.chat = ChatAssistant(self.tracker, self.engine, llm)
        self.capture: Optional[CaptureLoop] = None
        self.region: Optional[Region] = Region.load()
        self.last_frame: Optional[np.ndarray] = None
        self.last_observation: dict = {}
        self.last_quality: dict = {}
        self.last_analysis: dict = {}
        self.events: deque = deque(maxlen=300)
        self.subscribers: list[Callable[[dict], None]] = []
        self._analysis_sig = None
        self._lock = threading.RLock()
        self._analysis_thread: Optional[threading.Thread] = None
        self.tracker.on(self._on_tracker_event)

    # ------------------------------------------------------------------ events
    def subscribe(self, cb: Callable[[dict], None]) -> None:
        self.subscribers.append(cb)

    def unsubscribe(self, cb: Callable[[dict], None]) -> None:
        if cb in self.subscribers:
            self.subscribers.remove(cb)

    def _publish(self, msg: dict) -> None:
        for cb in list(self.subscribers):
            try:
                cb(msg)
            except Exception:
                pass

    def _on_tracker_event(self, kind: str, data: dict) -> None:
        ev = {"type": kind, "ts": time.time(), **{k: v for k, v in data.items() if k != "state"}}
        if kind == "hand_end":
            rec = data.get("record", {})
            self.opponents.ingest_hand(rec.get("actions", []), rec.get("players", []))
        self.events.append(ev)
        self._publish({"kind": "event", "event": ev})

    # ------------------------------------------------------------------ frames
    def process_frame(self, img: Optional[np.ndarray], quality: Optional[FrameQuality] = None) -> dict:
        from ..vision.types import TableObservation
        with self._lock:
            q = quality or assess_quality(img)
            self.last_quality = {"ok": q.ok, "score": q.score, "issues": q.issues}
            if img is None or not q.ok or self.pipeline is None:
                obs = TableObservation(frame_ok=False, quality=0.0, issues=q.issues)
            else:
                self.last_frame = img
                obs = self.pipeline.process(img)
                obs.quality = q.score
                obs.issues.extend(q.issues)
            self.last_observation = obs.as_dict()
            self.tracker.update(obs)
            self._publish({"kind": "state", "state": self.tracker.state.as_dict(), "observation": self.last_observation,
                           "quality": self.last_quality})
        self.schedule_analysis()
        return self.tracker.state.as_dict()

    def schedule_analysis(self, force: bool = False) -> None:
        sig = self.chat._signature()
        if not force and sig == self._analysis_sig:
            return
        if self._analysis_thread and self._analysis_thread.is_alive():
            return  # next frame will retrigger
        self._analysis_sig = sig

        def run():
            a = self.chat.analysis()
            self.last_analysis = a
            self._publish({"kind": "analysis", "analysis": a})

        self._analysis_thread = threading.Thread(target=run, daemon=True)
        self._analysis_thread.start()

    def analyze_now(self) -> dict:
        self.last_analysis = self.chat.analysis()
        self._analysis_sig = self.chat._signature()
        self._publish({"kind": "analysis", "analysis": self.last_analysis})
        return self.last_analysis

    # ------------------------------------------------------------------ capture
    def start_capture(self, region: Optional[Region] = None, fps: float = 4.0, source=None) -> None:
        self.stop_capture()
        if source is None:
            from ..capture.screen import MSSSource
            region = region or self.region or Region()
            self.region = region
            source = MSSSource(region)
        self.capture = CaptureLoop(source, self.process_frame, fps=fps)
        self.capture.start()

    def stop_capture(self) -> None:
        if self.capture:
            self.capture.stop()
            self.capture = None

    def status(self) -> dict:
        return {
            "capturing": bool(self.capture and self.capture.running),
            "frames": self.capture.frames if self.capture else 0,
            "lost": self.capture.lost if self.capture else 0,
            "region": self.region.__dict__ if self.region else None,
            "profile": self.profile.name if self.profile else None,
            "vision_ready": bool(self.pipeline and self.pipeline.ready),
            "llm": self.chat.llm is not None,
            "quality": self.last_quality,
        }
