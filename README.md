Real-time Object Detection and Tracking for Security

Pi Vision Lite is a lightweight computer vision system designed to run on Raspberry Pi or macOS/Linux.
It provides real-time object recognition, basic tracking, and security alerts through a simple Python package.

Features

Works with USB webcams or Pi Camera (via libcamera or v4l2 loopback).

Uses ONNX models (tested with YOLOv5n).

Bounding box drawing and object labels with OpenCV.

Centroid-based tracker with object IDs.

Intrusion monitoring:

Restricted zone monitoring.

Time-based activity limits (active hours).

Logs all alerts to file and prints them in terminal.

Optional MJPEG web server for remote viewing.

Benchmark tool for frame-per-second testing.

Project Layout
app_detect.py      # run detection with optional security alerts
app_track.py       # run tracking + alerts with object IDs
pi_vision_lite/
  vision/          # camera, detector, tracker modules
  utils/           # drawing helpers
  security/        # intrusion detection logic
  web/             # mjpeg streaming server
  benchmarks/      # fps benchmark tool
models/            # put ONNX models here (e.g. yolov5n.onnx)
requirements.txt   # dependencies

Installation
git clone <your-repo>
cd pi_vision_lite
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt


Install OpenCV via Homebrew if GUI support is missing on macOS:

brew install opencv

Usage
Detection
python -m app_detect --model models/yolov5n.onnx \
  --labels pi_vision_lite/coco_labels.txt \
  --source 0

Tracking
python -m app_track --model models/yolov5n.onnx \
  --labels pi_vision_lite/coco_labels.txt \
  --source 0

Security Parameters

--zone x1,y1,x2,y2 → restricted area inside the frame.

--alerts person,car → classes that trigger alerts.

--hours start,end → allowed time window (24h).

Example:

python -m app_detect --model models/yolov5n.onnx \
  --labels pi_vision_lite/coco_labels.txt \
  --source 0 \
  --zone 100,100,500,500 \
  --alerts person \
  --hours 8,22

Web Stream
python -m pi_vision_lite.web.stream --source 0 --port 8080


Open a browser at http://localhost:8080.

Benchmark
python -m pi_vision_lite.benchmarks.bench_fps \
  --model models/yolov5n.onnx \
  --labels pi_vision_lite/coco_labels.txt \
  --source 0

Logs

Alerts are stored in alerts.log by default.

Example entries:

[2025-09-10 21:15:23] 🚨 person entered restricted zone
[2025-09-10 22:01:10] ⚠️ Intrusion after hours: person

License

MIT License.