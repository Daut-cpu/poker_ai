"""Screen Capture module (spec section 3).

* monitor and rectangular region selection, persisted to JSON;
* frame capture at a configurable FPS (MSS backend, optional);
* change detection, lost-image detection and frame-quality control.

Only the user-selected region is captured. Nothing is sent to the poker
client and no client internals are accessed.
"""
from __future__ import annotations

import json
import threading
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterator, Optional, Protocol

import numpy as np

DEFAULT_REGION_FILE = Path.home() / ".poker_ai" / "region.json"


@dataclass
class Region:
    monitor: int = 1
    left: int = 0
    top: int = 0
    width: int = 1280
    height: int = 720

    def as_mss(self, monitor_origin: tuple[int, int] = (0, 0)) -> dict:
        return {"left": monitor_origin[0] + self.left, "top": monitor_origin[1] + self.top,
                "width": self.width, "height": self.height}

    def resized(self, width: int, height: int) -> "Region":
        return Region(self.monitor, self.left, self.top, max(1, width), max(1, height))

    def save(self, path: Path = DEFAULT_REGION_FILE) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls, path: Path = DEFAULT_REGION_FILE) -> Optional["Region"]:
        try:
            return cls(**json.loads(Path(path).read_text()))
        except (OSError, ValueError, TypeError):
            return None


class FrameSource(Protocol):
    def grab(self) -> Optional[np.ndarray]:
        """Return a BGR uint8 image or ``None`` when the image is lost."""


class MSSSource:
    """Captures a region of a monitor with the cross-platform ``mss`` library."""

    def __init__(self, region: Region):
        import mss  # optional dependency
        self._mss = mss.mss()
        self.region = region

    @property
    def monitors(self) -> list[dict]:
        return list(self._mss.monitors[1:])

    def grab(self) -> Optional[np.ndarray]:
        mons = self._mss.monitors
        if self.region.monitor >= len(mons):
            return None
        m = mons[self.region.monitor]
        try:
            shot = self._mss.grab(self.region.as_mss((m["left"], m["top"])))
        except Exception:
            return None
        img = np.asarray(shot)[:, :, :3]  # BGRA -> BGR
        return np.ascontiguousarray(img)

    def grab_monitor(self) -> np.ndarray:
        m = self._mss.monitors[self.region.monitor]
        return np.ascontiguousarray(np.asarray(self._mss.grab(m))[:, :, :3])


class ImageFileSource:
    """Feeds frames from image files (screenshots / recordings) - for tests and offline analysis."""

    def __init__(self, paths: list[str | Path], loop: bool = False):
        import cv2
        self._cv2 = cv2
        self.paths = [Path(p) for p in paths]
        self.loop = loop
        self.i = 0

    def grab(self) -> Optional[np.ndarray]:
        if not self.paths:
            return None
        if self.i >= len(self.paths):
            if not self.loop:
                return None
            self.i = 0
        img = self._cv2.imread(str(self.paths[self.i]))
        self.i += 1
        return img


class ArraySource:
    def __init__(self, frames: list[np.ndarray]):
        self.frames = list(frames)

    def grab(self) -> Optional[np.ndarray]:
        return self.frames.pop(0) if self.frames else None


@dataclass
class FrameQuality:
    ok: bool
    sharpness: float
    brightness: float
    contrast: float
    issues: list[str]

    @property
    def score(self) -> float:
        if not self.ok:
            return 0.0
        return float(min(1.0, self.sharpness / 150.0) * 0.5 + min(1.0, self.contrast / 40.0) * 0.5)


def assess_quality(img: Optional[np.ndarray], min_size: tuple[int, int] = (320, 180)) -> FrameQuality:
    if img is None or img.size == 0:
        return FrameQuality(False, 0, 0, 0, ["Нет изображения"])
    issues = []
    gray = img.mean(axis=2) if img.ndim == 3 else img.astype(float)
    brightness = float(gray.mean())
    contrast = float(gray.std())
    # Laplacian variance (focus measure) without requiring OpenCV
    g = gray.astype(np.float32)
    lap = -4 * g[1:-1, 1:-1] + g[:-2, 1:-1] + g[2:, 1:-1] + g[1:-1, :-2] + g[1:-1, 2:]
    sharpness = float(lap.var()) if lap.size else 0.0
    h, w = img.shape[:2]
    if w < min_size[0] or h < min_size[1]:
        issues.append(f"Слишком маленькая область захвата {w}x{h}")
    if brightness < 8:
        issues.append("Изображение почти чёрное (окно свёрнуто или перекрыто?)")
    if contrast < 3:
        issues.append("Изображение однотонное - стол не виден")
    if sharpness < 5:
        issues.append("Изображение размыто")
    ok = not any(("чёрное" in i or "однотонное" in i or "Нет изображения" in i) for i in issues)
    return FrameQuality(ok, sharpness, brightness, contrast, issues)


class ChangeDetector:
    """Skips frames that are visually identical to the previous processed one."""

    def __init__(self, threshold: float = 1.5, size: tuple[int, int] = (96, 54)):
        self.threshold = threshold
        self.size = size
        self._prev: Optional[np.ndarray] = None

    def _thumb(self, img: np.ndarray) -> np.ndarray:
        h, w = img.shape[:2]
        ys = np.linspace(0, h - 1, self.size[1]).astype(int)
        xs = np.linspace(0, w - 1, self.size[0]).astype(int)
        return img[ys][:, xs].astype(np.float32)

    def changed(self, img: np.ndarray) -> bool:
        t = self._thumb(img)
        if self._prev is None or self._prev.shape != t.shape:
            self._prev = t
            return True
        diff = float(np.abs(t - self._prev).mean())
        if diff >= self.threshold:
            self._prev = t
            return True
        return False


class CaptureLoop:
    """Grabs frames at ``fps`` in a background thread and calls ``on_frame``.

    ``on_frame(img, quality)`` receives ``img=None`` when the image is lost.
    """

    def __init__(self, source: FrameSource, on_frame: Callable[[Optional[np.ndarray], FrameQuality], None],
                 fps: float = 4.0, only_changes: bool = True):
        self.source = source
        self.on_frame = on_frame
        self.fps = fps
        self.detector = ChangeDetector() if only_changes else None
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.frames = 0
        self.lost = 0

    def frames_iter(self) -> Iterator[tuple[Optional[np.ndarray], FrameQuality]]:
        while not self._stop.is_set():
            img = self.source.grab()
            q = assess_quality(img)
            yield (img if q.ok else None), q

    def _run(self) -> None:
        period = 1.0 / max(0.1, self.fps)
        while not self._stop.is_set():
            t = time.perf_counter()
            img = self.source.grab()
            q = assess_quality(img)
            self.frames += 1
            if not q.ok:
                self.lost += 1
                self.on_frame(None, q)
            elif self.detector is None or self.detector.changed(img):
                self.on_frame(img, q)
            self._stop.wait(max(0.0, period - (time.perf_counter() - t)))

    def start(self) -> None:
        self._stop.clear()
        self._thread = threading.Thread(target=self._run, daemon=True, name="capture")
        self._thread.start()

    def stop(self) -> None:
        self._stop.set()
        if self._thread:
            self._thread.join(timeout=2)

    @property
    def running(self) -> bool:
        return bool(self._thread and self._thread.is_alive())


def select_region_interactive(monitor: int = 1) -> Optional[Region]:
    """Let the user drag a rectangle over a screenshot of the monitor (needs a GUI build of OpenCV)."""
    import cv2
    src = MSSSource(Region(monitor=monitor))
    full = src.grab_monitor()
    # On Retina/HiDPI screens the screenshot has more pixels than the monitor has
    # logical points, while capture regions are given in points.
    points_per_pixel = src.monitors[monitor - 1]["width"] / full.shape[1]
    scale = min(1.0, 1600 / full.shape[1])
    view = cv2.resize(full, None, fx=scale, fy=scale) if scale < 1 else full
    x, y, w, h = cv2.selectROI("Выделите область стола и нажмите Enter", view, showCrosshair=True)
    cv2.destroyAllWindows()
    if w == 0 or h == 0:
        return None
    k = points_per_pixel / scale
    return Region(monitor, int(x * k), int(y * k), int(w * k), int(h * k))
