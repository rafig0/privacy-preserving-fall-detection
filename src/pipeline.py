"""Keypoints-only pose pipeline for privacy-preserving activity monitoring.

Raw camera frames enter the pose estimator and are not returned from it.
Downstream rendering and future fall analysis consume keypoints only.
"""

from __future__ import annotations

import time
from collections import deque
from typing import Iterator, Optional

import cv2
import numpy as np

NUM_LANDMARKS = 33

POSE_CONNECTIONS = (
    (0, 1), (1, 2), (2, 3), (3, 7), (0, 4), (4, 5), (5, 6), (6, 8), (9, 10),
    (11, 12), (11, 13), (13, 15), (15, 17), (15, 19), (15, 21), (17, 19),
    (12, 14), (14, 16), (16, 18), (16, 20), (16, 22), (18, 20),
    (11, 23), (12, 24), (23, 24), (23, 25), (24, 26), (25, 27), (26, 28),
    (27, 29), (28, 30), (29, 31), (30, 32), (27, 31), (28, 32),
)


class PoseEstimator:
    """MediaPipe Pose wrapper: frame in, keypoints out."""

    def __init__(
        self,
        model_complexity: int = 1,
        min_detection_confidence: float = 0.5,
        min_tracking_confidence: float = 0.5,
    ) -> None:
        import mediapipe as mp

        if not hasattr(mp, "solutions"):
            raise RuntimeError(
                "This MediaPipe build has no `mp.solutions` (legacy Pose API). "
                "Install the version pinned in requirements.txt."
            )
        self._pose = mp.solutions.pose.Pose(
            model_complexity=model_complexity,
            min_detection_confidence=min_detection_confidence,
            min_tracking_confidence=min_tracking_confidence,
        )

    def process(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        rgb.flags.writeable = False
        result = self._pose.process(rgb)
        if not result.pose_landmarks:
            return None
        return np.array(
            [[landmark.x, landmark.y, landmark.z, landmark.visibility]
             for landmark in result.pose_landmarks.landmark],
            dtype=np.float32,
        )

    def close(self) -> None:
        self._pose.close()


class SyntheticEstimator:
    """Stand-in estimator for testing without a camera or MediaPipe."""

    _BASE = {
        0: (0.50, 0.12), 1: (0.49, 0.11), 2: (0.48, 0.11), 3: (0.47, 0.11),
        4: (0.51, 0.11), 5: (0.52, 0.11), 6: (0.53, 0.11), 7: (0.45, 0.12),
        8: (0.55, 0.12), 9: (0.49, 0.14), 10: (0.51, 0.14),
        11: (0.44, 0.25), 12: (0.56, 0.25), 13: (0.40, 0.38), 14: (0.60, 0.38),
        15: (0.38, 0.50), 16: (0.62, 0.50), 17: (0.37, 0.53), 18: (0.63, 0.53),
        19: (0.38, 0.53), 20: (0.62, 0.53), 21: (0.39, 0.52), 22: (0.61, 0.52),
        23: (0.46, 0.52), 24: (0.54, 0.52), 25: (0.46, 0.72), 26: (0.54, 0.72),
        27: (0.46, 0.92), 28: (0.54, 0.92), 29: (0.45, 0.95), 30: (0.55, 0.95),
        31: (0.48, 0.97), 32: (0.52, 0.97),
    }

    def __init__(self) -> None:
        self._frame_index = 0

    def process(self, frame_bgr: np.ndarray) -> Optional[np.ndarray]:
        sway = 0.01 * np.sin(self._frame_index / 10.0)
        self._frame_index += 1
        keypoints = np.zeros((NUM_LANDMARKS, 4), dtype=np.float32)
        for index, (x, y) in self._BASE.items():
            keypoints[index] = (x + sway, y, 0.0, 1.0)
        return keypoints

    def close(self) -> None:
        pass


def camera_frames(index: int = 0, mirror: bool = True) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(index)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open camera {index}.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield cv2.flip(frame, 1) if mirror else frame
    finally:
        capture.release()


def video_frames(path: str) -> Iterator[np.ndarray]:
    capture = cv2.VideoCapture(path)
    if not capture.isOpened():
        capture.release()
        raise RuntimeError(f"Could not open video file {path!r}.")
    try:
        while True:
            ok, frame = capture.read()
            if not ok:
                break
            yield frame
    finally:
        capture.release()


def synthetic_frames(
    count: Optional[int] = None,
    size: tuple[int, int] = (480, 640),
) -> Iterator[np.ndarray]:
    """Generate deterministic noise frames for privacy-audit testing."""
    rng = np.random.default_rng(0)
    frame_index = 0
    while count is None or frame_index < count:
        yield rng.integers(0, 256, size=(*size, 3), dtype=np.uint8)
        frame_index += 1


def render_skeleton(
    keypoints: Optional[np.ndarray],
    size: tuple[int, int] = (480, 640),
    min_visibility: float = 0.5,
    caption: str = "",
) -> np.ndarray:
    height, width = size
    canvas = np.zeros((height, width, 3), dtype=np.uint8)
    if keypoints is None:
        cv2.putText(
            canvas,
            "no person detected",
            (12, height - 14),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (120, 120, 120),
            1,
            cv2.LINE_AA,
        )
    else:
        points = [(int(x * width), int(y * height)) for x, y, _, _ in keypoints]
        visibility = keypoints[:, 3]
        for start, end in POSE_CONNECTIONS:
            if visibility[start] >= min_visibility and visibility[end] >= min_visibility:
                cv2.line(canvas, points[start], points[end], (255, 255, 255), 2, cv2.LINE_AA)
        for index, point in enumerate(points):
            if visibility[index] >= min_visibility:
                cv2.circle(canvas, point, 3, (0, 255, 255), -1, cv2.LINE_AA)
    if caption:
        cv2.putText(
            canvas,
            caption,
            (12, 24),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            1,
            cv2.LINE_AA,
        )
    return canvas


class Throughput:
    """Track rolling FPS and per-frame pose latency."""

    def __init__(self, window: int = 60) -> None:
        self._recent = deque(maxlen=window)
        self._latencies = []
        self._first: Optional[float] = None
        self._last: Optional[float] = None

    def tick(self, latency_s: float) -> None:
        now = time.perf_counter()
        self._recent.append(now)
        self._latencies.append(latency_s)
        if self._first is None:
            self._first = now
        self._last = now

    @property
    def fps(self) -> float:
        if len(self._recent) < 2:
            return 0.0
        return (len(self._recent) - 1) / (self._recent[-1] - self._recent[0])

    def summary(self) -> str:
        count = len(self._latencies)
        if count < 2 or self._last is None or self._first is None or self._last == self._first:
            return f"frames={count} (too few to report throughput)"
        mean_fps = (count - 1) / (self._last - self._first)
        latency_ms = np.array(self._latencies) * 1000.0
        return (
            f"frames={count}  mean_fps={mean_fps:.1f}  "
            f"pose_latency_ms: median={np.median(latency_ms):.1f} "
            f"p95={np.percentile(latency_ms, 95):.1f}"
        )
