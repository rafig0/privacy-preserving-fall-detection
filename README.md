# Privacy-Preserving Fall Detection for Elderly Care

A real-time AI/ML-based elderly-monitoring system that uses **MediaPipe Pose** and **OpenCV** to represent a person as an anonymous skeleton rather than relying on facial recognition or storing camera footage. The system detects falls, abnormal activity, and inactivity from body-keypoint sequences.

## Features

- Live webcam capture
- MediaPipe Pose extraction of 33 body landmarks
- Real-time skeletal overlay
- Mirrored preview for a natural webcam experience
- Simple keyboard control to quit

## Privacy approach

The intended recognition pipeline operates on skeletal keypoints, not identity features such as a face, clothing, or room details. Frames are processed in memory for pose estimation and the application does not save webcam footage. The planned skeleton-only view will render the landmarks on a black background, enabling activity analysis from anonymous body geometry.

## Demonstration

The system presents two live views: a camera view for demonstration and a skeleton view that represents the anonymous data used for activity recognition. This side-by-side design makes the privacy-preserving approach visible while retaining enough body-motion information to identify abnormal events.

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

1. OpenCV receives frames from a live camera or prerecorded video.
2. MediaPipe Pose estimates 33 body landmarks.
3. The landmark connections are rendered as an anonymous skeleton on a black background.
4. Landmark sequences are analysed by an activity-recognition model.
5. The system identifies falls and abnormal inactivity, then displays alerts when needed.

## Technology

- Python
- OpenCV
- MediaPipe Pose
- NumPy
- PyTorch or TensorFlow

## Dataset references

The activity-recognition component is designed around publicly available fall-detection datasets, including **UR Fall Detection** and **Le2i Fall Detection**.

## Future scope

- Caregiver notifications
- Multi-person detection
- Edge deployment
- Smart healthcare-system integration

## License

No license has been selected yet. Add a license file before distributing or reusing this project publicly.
