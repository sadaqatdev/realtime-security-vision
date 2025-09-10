# #!/usr/bin/env python3
# from __future__ import annotations
# import argparse, time
# import cv2, numpy as np
# from pi_vision_lite.vision.camera import Camera
# from pi_vision_lite.vision.detector import YoloOnnxDetector
# from pi_vision_lite.utils.draw import draw_boxes

# def load_labels(path: str) -> list[str]:
#     with open(path, "r") as f:
#         return [l.strip() for l in f if l.strip()]

# def main():
#     ap = argparse.ArgumentParser()
#     ap.add_argument("--model", required=True, help="ONNX model path (e.g., models/yolov5n.onnx)")
#     ap.add_argument("--labels", required=True, help="Labels file (one per line)")
#     ap.add_argument("--source", default="0", help="Camera index or stream URL")
#     ap.add_argument("--width", type=int, default=640)
#     ap.add_argument("--height", type=int, default=480)
#     ap.add_argument("--conf", type=float, default=0.25)
#     ap.add_argument("--iou", type=float, default=0.45)
#     ap.add_argument("--headless", action="store_true", help="Do not show window, just print FPS")
#     args = ap.parse_args()

#     source = int(args.source) if args.source.isdigit() else args.source
#     cam = Camera(source, width=args.width, height=args.height)
#     det = YoloOnnxDetector(args.model, conf_thr=args.conf, iou_thr=args.iou, input_size=(640,640))
#     labels = load_labels(args.labels)

#     t0, frames = time.time(), 0
#     try:
#         while True:
#             frame = cam.read()
#             dets = det.infer(frame)
#             boxes = [d.box for d in dets]
#             scores = [d.score for d in dets]
#             class_ids = [d.class_id for d in dets]
#             vis = draw_boxes(frame, boxes, scores, class_ids, labels, ids=None, score_thr=args.conf)
#             frames += 1
#             if not args.headless:
#                 cv2.imshow("Pi Vision Lite — Detect", vis)
#                 if cv2.waitKey(1) & 0xFF == 27:
#                     break
#             else:
#                 if frames % 30 == 0:
#                     fps = frames / (time.time() - t0)
#                     print(f"FPS: {fps:.1f}")
#     finally:
#         cam.release()
#         cv2.destroyAllWindows()

# if __name__ == "__main__":
#     main()

#!/usr/bin/env python3
from __future__ import annotations
import argparse, time
import cv2, numpy as np
from pi_vision_lite.vision.camera import Camera
from pi_vision_lite.vision.detector import YoloOnnxDetector
from pi_vision_lite.utils.draw import draw_boxes
from pi_vision_lite.security.intrusion import IntrusionDetector   # 🔒 added import

def load_labels(path: str) -> list[str]:
    with open(path, "r") as f:
        return [l.strip() for l in f if l.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, help="ONNX model path (e.g., models/yolov5n.onnx)")
    ap.add_argument("--labels", required=True, help="Labels file (one per line)")
    ap.add_argument("--source", default="0", help="Camera index or stream URL")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--headless", action="store_true", help="Do not show window, just print FPS")

    # 🔒 Security-related arguments
    ap.add_argument("--zone", type=str, default="200,150,400,400",
                    help="Restricted zone as x1,y1,x2,y2")
    ap.add_argument("--alerts", type=str, default="person",
                    help="Comma-separated classes to trigger alerts")
    ap.add_argument("--hours", type=str, default="6,20",
                    help="Active hours start,end (24h format)")

    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cam = Camera(source, width=args.width, height=args.height)
    det = YoloOnnxDetector(args.model, conf_thr=args.conf, iou_thr=args.iou, input_size=(640,640))
    labels = load_labels(args.labels)

    # 🔒 Parse and create intrusion detector
    zx1, zy1, zx2, zy2 = map(int, args.zone.split(","))
    start_h, end_h = map(int, args.hours.split(","))
    alert_classes = [c.strip() for c in args.alerts.split(",") if c.strip()]

    intrusion = IntrusionDetector(
        restricted_zone=(zx1, zy1, zx2, zy2),
        log_path="alerts.log",
        alert_classes=alert_classes,
        active_hours=(start_h, end_h)
    )

    t0, frames = time.time(), 0
    try:
        while True:
            frame = cam.read()
            dets = det.infer(frame)
            boxes = [d.box for d in dets]
            scores = [d.score for d in dets]
            class_ids = [d.class_id for d in dets]

            # 🔒 Run intrusion detection
            alerts = intrusion.check(dets, labels)
            if alerts:
                for a in alerts:
                    print(a)   # You can replace with sound/email later

            vis = draw_boxes(frame, boxes, scores, class_ids, labels, ids=None, score_thr=args.conf)
            frames += 1
            if not args.headless:
                cv2.imshow("Pi Vision Lite — Detect", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            else:
                if frames % 30 == 0:
                    fps = frames / (time.time() - t0)
                    print(f"FPS: {fps:.1f}")
    finally:
        cam.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()

