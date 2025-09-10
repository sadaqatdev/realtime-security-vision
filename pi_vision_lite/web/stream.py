#!/usr/bin/env python3
from __future__ import annotations
import argparse, time
import cv2
from flask import Flask, Response
from pi_vision_lite.vision.camera import Camera

app = Flask(__name__)
camera = None

def gen():
    global camera
    while True:
        frame = camera.read()
        ok, buf = cv2.imencode(".jpg", frame, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
        if not ok: 
            continue
        yield (b"--frame\r\nContent-Type: image/jpeg\r\n\r\n" + bytearray(buf) + b"\r\n")
        time.sleep(0.01)

@app.route("/")
def index():
    return Response(gen(), mimetype="multipart/x-mixed-replace; boundary=frame")

def main():
    global camera
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="0")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=5000)
    args = ap.parse_args()
    source = int(args.source) if args.source.isdigit() else args.source
    camera = Camera(source, width=args.width, height=args.height)
    app.run(host=args.host, port=args.port, threaded=True)

if __name__ == "__main__":
    main()
