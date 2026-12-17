# Privacy-Preserving Fall Detection

A real-time pose pipeline built on one rule: **the camera image stays inside the pose-estimation step.** Only 33 body keypoints come out, and everything downstream (display today, activity analysis next) works on those keypoints.

> **Status: Work in progress (v0.2).** The privacy layer and pose pipeline are implemented and independently verifiable. Fall analysis and evaluation are planned as next milestones. This project makes no accuracy claims yet.

## At a glance

| Component | Status | Where |
|---|---|---|
| Live capture + 33-landmark pose extraction (MediaPipe Pose) | Implemented | `src/pipeline.py` |
| Keypoints-only boundary: pose stage returns `(33, 4)` arrays, never pixels | Implemented | `PoseEstimator.process` |
| Skeleton-only display on a black canvas (camera image hidden by default) | Implemented | `render_skeleton`, `src/main.py` |
| Throughput measurement (FPS, median / p95 pose latency) | Implemented | `Throughput`, printed on exit |
| Automated privacy audit with a negative control | Implemented | `tests/verify_privacy.py` |
| Rule-based fall heuristic | Planned (M2) | |
| Evaluation on UR Fall + Le2i | Planned (M3) | |
| Learned temporal model and privacy-accuracy comparison | Planned (M4) | |
| Edge deployment and caregiver alerts | Planned (M5) | |

## Privacy properties and scope

**Application design:** frames are processed in memory and the application does not intentionally write them to disk or send them over a network. The pose step returns keypoints, and downstream display and analysis use those keypoints rather than pixels. By default the camera image is not displayed; `--show-camera` is an explicit debug opt-in.

**Limits:** the audit checks common Python-level file-write and network paths; it is not an OS-level sandbox and does not trace native-library syscalls. It cannot establish what webcam drivers, swap or hibernation files, other software, or the operating system may retain or do. A skeleton is *anonymous, not provably unlinkable*: gait and body proportions may carry identifying signal.

### Verify it yourself

```bash
python tests/verify_privacy.py                        # real MediaPipe, 120 noise frames
python tests/verify_privacy.py --estimator synthetic  # no MediaPipe needed
```

The audit arms tripwires, runs the pipeline, and checks for common Python-level persistence or network attempts:

- `cv2.imwrite`, `cv2.VideoWriter`, Python file-opening APIs, socket connections, and DNS lookup attempts are blocked
- the pose stage may only return a `(33, 4)` float32 array or `None`
- the working and temp directories must be empty afterwards
- a **negative control** first proves the tripwires fire

## Architecture

```mermaid
flowchart LR
    CAM["Camera / video"] -->|BGR frame| EST
    subgraph B["Privacy boundary: downstream code sees keypoints only"]
        EST["PoseEstimator.process"]
    end
    EST -->|"33 x 4 keypoints"| RND["Skeleton renderer"]
    RND --> VIEW["Skeleton-only view"]
    EST -.->|planned| FALL["Fall analysis (M2)"]
    FALL -.->|planned| ALERT["Alerts (M5)"]
```

## Quick start

```bash
python -m pip install -r requirements.txt
python src/main.py                    # live webcam, skeleton-only view ('q' quits)
python src/main.py --show-camera      # debug only: camera image beside the skeleton
python src/main.py --video clip.mp4 --headless --max-frames 300   # reproducible benchmark
```

On exit it prints throughput, for example `frames=300  mean_fps=...  pose_latency_ms: median=... p95=...`. Numbers depend on hardware, so run it on yours rather than trusting a figure in a README.

## Roadmap

| Milestone | Scope | Status |
|---|---|---|
| **M1** Privacy-preserving pose pipeline | Capture, 33 keypoints, skeleton-only view, benchmark, privacy audit | Done |
| **M2** Rule-based fall heuristic | Features from keypoints: hip-centre vertical velocity, torso inclination, keypoint bounding-box aspect ratio, and a post-event inactivity window | Planned |
| **M3** Honest evaluation | UR Fall and Le2i; held-out test sequences; sensitivity, specificity, false alarms per hour, detection delay, and documented failure cases | Planned |
| **M4** Learned model and trade-off study | Small temporal model on keypoint windows vs the M2 heuristic; measure accuracy retained under keypoint-only input | Planned |
| **M5** Edge and alerts | Run on a Raspberry Pi; caregiver notification | Planned |

## Design decisions

- **Keypoints, not pixels, as the interface.** A hard function boundary is easier to audit than a convention.
- **Skeleton-only by default.** Showing the camera image is an explicit `--show-camera` opt-in.
- **Tests that can fail.** The audit includes a negative control and checks for attempted image writes, file writes, network calls, and raw-pixel returns.

## Known limitations

Single person, fixed camera angle, no occlusion handling, and the legacy MediaPipe Pose API. Fall analysis, evaluation, and alerting remain future milestones.

## Project structure

```
src/
  main.py             # live loop: skeleton-only view, FPS overlay, benchmark summary
  pipeline.py         # PoseEstimator, renderer, frame sources, throughput meter
tests/
  verify_privacy.py   # privacy audit with tripwires and a negative control
requirements.txt
README.md
```
