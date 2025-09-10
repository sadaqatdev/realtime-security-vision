#!/usr/bin/env python3
from __future__ import annotations
import argparse, time
import cv2, numpy as np
from pi_vision_lite.vision.camera import Camera
from pi_vision_lite.vision.detector import YoloOnnxDetector
from pi_vision_lite.vision.tracker import CentroidTracker
from pi_vision_lite.utils.draw import draw_boxes

def load_labels(path: str) -> list[str]:
    with open(path, "r") as f:
        return [l.strip() for l in f if l.strip()]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--labels", required=True)
    ap.add_argument("--source", default="0")
    ap.add_argument("--width", type=int, default=640)
    ap.add_argument("--height", type=int, default=480)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--iou", type=float, default=0.45)
    ap.add_argument("--track-class", default=None, help="Only track this class name (optional)")
    args = ap.parse_args()

    source = int(args.source) if args.source.isdigit() else args.source
    cam = Camera(source, width=args.width, height=args.height)
    det = YoloOnnxDetector(args.model, conf_thr=args.conf, iou_thr=args.iou, input_size=(640,640))
    labels = load_labels(args.labels)
    tracker = CentroidTracker(max_miss=12, max_dist=90)

    try:
        while True:
            frame = cam.read()
            dets = det.infer(frame)
            # Filter by class if requested
            if args.track_class is not None and args.track_class in labels:
                cls_id = labels.index(args.track_class)
                dets = [d for d in dets if d.class_id == cls_id]

            boxes = [d.box for d in dets]
            scores = [d.score for d in dets]
            class_ids = [d.class_id for d in dets]
            tracks = tracker.update(boxes)
            ids = []
            for b in boxes:
                # associate box → track by nearest centroid
                # simple nearest lookup
                bx, by = ( (b[0]+b[2])//2, (b[1]+b[3])//2 )
                tid = None
                dmin = 1e9
                for t in tracks:
                    tx, ty = ( (t.box[0]+t.box[2])//2, (t.box[1]+t.box[3])//2 )
                    d = abs(tx-bx)+abs(ty-by)
                    if d < dmin:
                        dmin, tid = d, t.id
                ids.append(tid if tid is not None else -1)

            vis = draw_boxes(frame, boxes, scores, class_ids, labels, ids=ids, score_thr=args.conf)
            cv2.imshow("Pi Vision Lite — Track", vis)
            if cv2.waitKey(1) & 0xFF == 27:
                break
    finally:
        cam.release()
        cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
