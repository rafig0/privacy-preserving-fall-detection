"""Privacy-preserving pose monitoring: live skeleton-only view.

The camera image is not displayed by default. Frames are processed in memory
and the pose estimator exposes only 33 body keypoints to downstream code.

Examples
--------
    python src/main.py
    python src/main.py --show-camera
    python src/main.py --video clip.mp4 --headless --max-frames 300
    python src/main.py --synthetic --headless --max-frames 100

Press 'q' in the window to quit. A throughput summary prints on exit.
"""

from __future__ import annotations

import argparse
import sys
import time
from typing import Iterator

import cv2
import numpy as np

from pipeline import (
    PoseEstimator,
    SyntheticEstimator,
    Throughput,
    camera_frames,
    render_skeleton,
    synthetic_frames,
    video_frames,
)

WINDOW = "Skeleton view (privacy mode)"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--camera", type=int, default=0, help="webcam index (default 0)")
    source.add_argument("--video", type=str, help="video file instead of a webcam")
    source.add_argument(
        "--synthetic",
        action="store_true",
        help="use noise frames and a stand-in estimator; no camera or MediaPipe needed",
    )
    parser.add_argument(
        "--show-camera",
        action="store_true",
        help="opt-in debug view: show the camera frame beside the skeleton",
    )
    parser.add_argument("--headless", action="store_true", help="run without opening a window")
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="stop after N frames (0 = run until 'q' or input ends)",
    )
    args = parser.parse_args()
    if args.max_frames < 0:
        parser.error("--max-frames must be non-negative")
    return args


def open_source(args: argparse.Namespace) -> Iterator[np.ndarray]:
    if args.synthetic:
        return synthetic_frames(args.max_frames or None)
    if args.video:
        return video_frames(args.video)
    return camera_frames(args.camera)


def close_windows() -> None:
    try:
        cv2.destroyAllWindows()
    except cv2.error:
        pass


def main() -> int:
    args = parse_args()
    try:
        estimator = SyntheticEstimator() if args.synthetic else PoseEstimator()
    except RuntimeError as err:
        print(f"Error: {err}")
        return 1
    try:
        frames = open_source(args)
        first = next(frames, None)
    except RuntimeError as err:
        estimator.close()
        print(f"Error: {err}")
        return 1
    if first is None:
        print("Error: no frames received.")
        estimator.close()
        return 1

    meter = Throughput()
    try:
        frame = first
        frame_index = 0
        while frame is not None:
            frame_index += 1
            start = time.perf_counter()
            keypoints = estimator.process(frame)
            meter.tick(time.perf_counter() - start)

            if not args.headless:
                view = render_skeleton(
                    keypoints,
                    frame.shape[:2],
                    caption=f"{meter.fps:5.1f} FPS",
                )
                if args.show_camera:
                    view = np.hstack([frame, view])
                cv2.imshow(WINDOW, view)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break
            if args.max_frames and frame_index >= args.max_frames:
                break
            frame = next(frames, None)
    finally:
        frames.close()
        estimator.close()
        close_windows()
        print(meter.summary())
    return 0


if __name__ == "__main__":
    sys.exit(main())
