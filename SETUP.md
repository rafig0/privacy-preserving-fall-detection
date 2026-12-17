# Local Setup

## Prerequisites

- Python 3.10 to 3.12 (the pinned MediaPipe version provides wheels for this range)
- A working webcam
- Windows, macOS, or Linux

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/rafig0/privacy-preserving-fall-detection.git
   cd privacy-preserving-fall-detection
   ```

2. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

3. Activate the environment.

   **Windows (PowerShell):**

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS/Linux:**

   ```bash
   source .venv/bin/activate
   ```

4. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Run the application

From the project root, run:

```bash
python src/main.py
```

The application opens a skeleton-only window by default. Press **q** while the window is selected to exit. To explicitly show the camera image beside the skeleton, run:

```bash
python src/main.py --show-camera
```

Other useful modes:

```bash
python src/main.py --video clip.mp4 --headless --max-frames 300
python src/main.py --synthetic --headless --max-frames 100
```

## Verify the privacy pipeline

Run the audit with MediaPipe:

```bash
python tests/verify_privacy.py
```

Or exercise the audit without a camera or MediaPipe:

```bash
python tests/verify_privacy.py --estimator synthetic
```

The audit instruments common Python-level persistence and networking APIs. It is not an OS-level sandbox and does not prove what native libraries or the operating system may retain.
