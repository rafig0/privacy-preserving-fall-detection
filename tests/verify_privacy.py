#!/usr/bin/env python3
"""Audit common Python-level persistence and network paths in the pose pipeline.

This is an application-level check, not an OS-level or native-library sandbox.
It cannot establish what webcam drivers, native code, or the operating system
may retain.
"""

from __future__ import annotations

import argparse
import builtins
import contextlib
import io
import os
import socket
import sys
import tempfile
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from pipeline import (  # noqa: E402
    NUM_LANDMARKS,
    PoseEstimator,
    SyntheticEstimator,
    render_skeleton,
    synthetic_frames,
)


class PrivacyViolation(RuntimeError):
    """Raised when an audited operation tries to persist or transmit data."""


def _is_write_mode(mode: object) -> bool:
    return any(flag in str(mode) for flag in "wax+")


@contextlib.contextmanager
def tripwires():
    def blocked(operation):
        def raise_violation(*_args, **_kwargs):
            raise PrivacyViolation(f"blocked: {operation}")
        return raise_violation

    real_builtin_open = builtins.open
    real_io_open = io.open
    real_os_open = os.open

    def guarded_open(file, mode="r", *args, **kwargs):
        if _is_write_mode(mode):
            raise PrivacyViolation(f"blocked: open({file!r}, {mode!r})")
        return real_builtin_open(file, mode, *args, **kwargs)

    def guarded_io_open(file, mode="r", *args, **kwargs):
        if _is_write_mode(mode):
            raise PrivacyViolation(f"blocked: io.open({file!r}, {mode!r})")
        return real_io_open(file, mode, *args, **kwargs)

    def guarded_os_open(file, flags, mode=0o777, *, dir_fd=None):
        write_flags = os.O_WRONLY | os.O_RDWR | os.O_CREAT | os.O_TRUNC | os.O_APPEND
        if flags & write_flags:
            raise PrivacyViolation(f"blocked: os.open({file!r}, flags={flags})")
        if dir_fd is None:
            return real_os_open(file, flags, mode)
        return real_os_open(file, flags, mode, dir_fd=dir_fd)

    class BlockedWriter:
        def __init__(self, *_args, **_kwargs):
            raise PrivacyViolation("blocked: cv2.VideoWriter")

    patches = [
        (cv2, "imwrite", blocked("cv2.imwrite")),
        (cv2, "VideoWriter", BlockedWriter),
        (builtins, "open", guarded_open),
        (io, "open", guarded_io_open),
        (os, "open", guarded_os_open),
        (socket.socket, "connect", blocked("socket.connect")),
        (socket.socket, "connect_ex", blocked("socket.connect_ex")),
        (socket.socket, "sendto", blocked("socket.sendto")),
        (socket, "create_connection", blocked("socket.create_connection")),
        (socket, "getaddrinfo", blocked("DNS lookup")),
    ]
    saved = [(obj, name, getattr(obj, name)) for obj, name, _ in patches]
    try:
        for obj, name, replacement in patches:
            setattr(obj, name, replacement)
        yield
    finally:
        for obj, name, original in saved:
            setattr(obj, name, original)


def _probe_connect() -> None:
    connection = socket.socket()
    try:
        connection.connect(("127.0.0.1", 9))
    finally:
        connection.close()


def check_tripwires_fire() -> None:
    probes = {
        "cv2.imwrite": lambda: cv2.imwrite(
            "probe.png", np.zeros((2, 2, 3), dtype=np.uint8)
        ),
        "cv2.VideoWriter": lambda: cv2.VideoWriter("probe.avi", 0, 1.0, (2, 2)),
        "open(..., 'wb')": lambda: open("probe.bin", "wb"),
        "Path.write_bytes": lambda: Path("probe-pathlib.bin").write_bytes(b"probe"),
        "os.open for writing": lambda: os.open(
            "probe-os.bin", os.O_CREAT | os.O_WRONLY
        ),
        "socket.connect": _probe_connect,
        "DNS lookup": lambda: socket.getaddrinfo("example.com", 443),
    }
    with tripwires():
        for name, probe in probes.items():
            try:
                probe()
            except PrivacyViolation:
                continue
            raise AssertionError(f"tripwire did not fire for {name}")


def audit_pipeline(estimator, frame_count: int) -> tuple[bool, list[str]]:
    problems: list[str] = []
    with tempfile.TemporaryDirectory() as temp_dir:
        previous_cwd, previous_temp = os.getcwd(), tempfile.tempdir
        os.chdir(temp_dir)
        tempfile.tempdir = temp_dir
        try:
            with tripwires():
                for frame in synthetic_frames(frame_count):
                    keypoints = estimator.process(frame)
                    if keypoints is not None and not (
                        isinstance(keypoints, np.ndarray)
                        and keypoints.shape == (NUM_LANDMARKS, 4)
                        and keypoints.dtype == np.float32
                    ):
                        problems.append(
                            "pose stage returned unexpected output "
                            f"{getattr(keypoints, 'shape', type(keypoints))}"
                        )
                        break
                    render_skeleton(keypoints, frame.shape[:2])
        except PrivacyViolation as error:
            problems.append(str(error))
        finally:
            os.chdir(previous_cwd)
            tempfile.tempdir = previous_temp
        leftovers = [path.name for path in Path(temp_dir).rglob("*")]
        if leftovers:
            problems.append(f"files created during run: {leftovers}")
    return not problems, problems


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument(
        "--estimator",
        choices=["mediapipe", "synthetic"],
        default="mediapipe",
    )
    args = parser.parse_args()
    if args.frames < 1:
        parser.error("--frames must be at least 1")

    try:
        estimator = PoseEstimator() if args.estimator == "mediapipe" else SyntheticEstimator()
    except RuntimeError as error:
        print(f"Could not start the pose estimator: {error}")
        return 2

    failed = False
    try:
        check_tripwires_fire()
        print("[PASS] write, connection, and DNS tripwires fired in negative controls")
    except AssertionError as error:
        failed = True
        print(f"[FAIL] {error}")

    try:
        ok, problems = audit_pipeline(estimator, args.frames)
    finally:
        estimator.close()
    if ok:
        print(f"[PASS] {args.frames} frames completed without audited writes or network calls")
        print("[PASS] pose stage returned only (33, 4) float32 keypoints or None")
        print("[PASS] no files were created in the working or temp directory")
    else:
        failed = True
        for problem in problems:
            print(f"[FAIL] {problem}")
    print("\nResult:", "FAILED" if failed else "all privacy checks passed")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
