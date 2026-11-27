# Privacy-Preserving Fall Detection

A real-time elderly-monitoring prototype that uses **MediaPipe Pose** and **OpenCV** to represent a person as an anonymous skeleton rather than relying on facial recognition or storing camera footage. It is the pose-estimation foundation for detecting falls, abnormal activity, and inactivity from body-keypoint sequences.

> **Current implementation:** live webcam pose extraction and skeletal overlay. Fall/abnormal-activity classification, alerts, and a separate black-background skeleton view are planned next.

## Features

- Live webcam capture
- MediaPipe Pose extraction of 33 body landmarks
- Real-time skeletal overlay
- Mirrored preview for a natural webcam experience
- Simple keyboard control to quit

## Privacy approach

The intended recognition pipeline operates on skeletal keypoints, not identity features such as a face, clothing, or room details. Frames are processed in memory for pose estimation and the application does not save webcam footage. The planned skeleton-only view will render the landmarks on a black background, enabling activity analysis from anonymous body geometry.

## Demo

Run the application to open a window named **Pose Detection**. Stand in view of the camera and the detected body skeleton will be drawn over the video feed. The live camera view is currently retained for demonstration; it is not written to disk.

## Prerequisites

- Python 3.10 or newer
- A working webcam
- Windows, macOS, or Linux

## Installation

1. Clone the repository:

   ```bash
   git clone https://github.com/<your-username>/fall-detection.git
   cd fall-detection
   ```

2. Create and activate a virtual environment:

   ```bash
   python -m venv .venv
   ```

   **Windows (PowerShell):**

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

   **macOS/Linux:**

   ```bash
   source .venv/bin/activate
   ```

3. Install the dependencies:

   ```bash
   pip install -r requirements.txt
   ```

## Usage

From the project root, run:

```bash
python src/main.py
```

Press **Q** while the video window is selected to close the application.

## Project structure

```text
fall-detection/
├── src/
│   └── main.py           # Webcam capture and MediaPipe pose visualization
├── videos/               # Optional video inputs
├── output/               # Generated output files
├── requirements.txt      # Python dependencies
└── README.md
```

## How it works

1. OpenCV reads frames from the default webcam.
2. Each frame is mirrored and converted from BGR to RGB.
3. MediaPipe Pose estimates 33 body landmarks.
4. The landmark connections are rendered as a skeleton.
5. A future classifier will consume landmark sequences—not raw video—to identify falls and abnormal inactivity.

## Roadmap

- [ ] Render an anonymous skeleton-only view on a black background
- [ ] Detect fall-like postures from pose landmarks
- [ ] Train and evaluate a skeleton-based activity classifier using UR Fall and Le2i datasets
- [ ] Add temporal analysis to distinguish falls from normal movement and inactivity
- [ ] Trigger on-screen/audio alerts
- [ ] Support video-file input and saved recordings
- [ ] Add tests and configurable camera settings

## Contributing

Suggestions and pull requests are welcome. For substantial changes, please open an issue first to discuss the proposed update.

## License

No license has been selected yet. Add a license file before distributing or reusing this project publicly.
