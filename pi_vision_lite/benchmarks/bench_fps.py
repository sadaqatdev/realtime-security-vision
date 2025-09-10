#!/usr/bin/env python3
from __future__ import annotations
import argparse, time
from pi_vision_lite.vision.camera import Camera
from pi_vision_lite.vision.detector import YoloOnnxDetector

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--source", default="0")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--seconds", type=int, default=10)
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cam = Camera(source, width=args.width, height=args.height)
    det = YoloOnnxDetector(args.model)

    frames, t0 = 0, time.time()
    try:
        while time.time() - t0 < args.seconds:
            frame = cam.read()
            det.infer(frame)
            frames += 1
    finally:
        cam.release()
    fps = frames / (time.time() - t0)
    print(f"Average FPS ({args.width}x{args.height}, {args.seconds}s): {fps:.2f}")

if __name__ == "__main__":
    main()
