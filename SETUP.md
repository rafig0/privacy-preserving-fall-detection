# Local Setup

This document contains the local environment setup and usage steps for the project.

## Prerequisites

- Python 3.10 or newer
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

## Usage

From the project root, run:

```bash
python src/main.py
```

The application opens a window titled **Pose Detection**. Press **Q** while that window is selected to exit.
