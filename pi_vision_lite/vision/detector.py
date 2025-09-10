from __future__ import annotations
from dataclasses import dataclass
from typing import List, Tuple
import cv2
import numpy as np

@dataclass
class Detection:
    box: Tuple[int,int,int,int]
    score: float
    class_id: int

class YoloOnnxDetector:
    """Tiny wrapper around OpenCV DNN for YOLO ONNX (e.g., yolov5n, yolov8n)."""
    def __init__(self, model_path: str, conf_thr: float = 0.25, iou_thr: float = 0.45, input_size=(640,640)):
        self.net = cv2.dnn.readNetFromONNX(model_path)
        self.conf_thr = conf_thr
        self.iou_thr = iou_thr
        self.input_size = input_size

        # Use OpenCV's default backend; on Pi 5 with NPU this falls back to CPU.
        self.net.setPreferableBackend(cv2.dnn.DNN_BACKEND_OPENCV)
        self.net.setPreferableTarget(cv2.dnn.DNN_TARGET_CPU)

    def _preprocess(self, image: np.ndarray) -> np.ndarray:
        blob = cv2.dnn.blobFromImage(image, 1/255.0, self.input_size, swapRB=True, crop=False)
        return blob

    def _nms(self, boxes, scores, class_ids):
        idxs = cv2.dnn.NMSBoxes(boxes, scores, self.conf_thr, self.iou_thr)
        if len(idxs) == 0:
            return [], [], []
        idxs = [i[0] if isinstance(i, (list,tuple,np.ndarray)) else int(i) for i in idxs]
        return [boxes[i] for i in idxs], [scores[i] for i in idxs], [class_ids[i] for i in idxs]

    def infer(self, image: np.ndarray) -> List[Detection]:
        h, w = image.shape[:2]
        self.net.setInput(self._preprocess(image))
        out = self.net.forward()

        # YOLOv5/v8 ONNX typical output [1, N, 85]; [x, y, w, h, conf, ...classes...]
        if out.ndim == 3:
            out = out[0]
        boxes, scores, class_ids = [], [], []
        for row in out:
            conf = float(row[4])
            if conf < self.conf_thr:
                continue
            class_scores = row[5:]
            cid = int(np.argmax(class_scores))
            cls_score = float(class_scores[cid])
            score = conf * cls_score
            if score < self.conf_thr:
                continue
            cx, cy, bw, bh = row[0], row[1], row[2], row[3]
            x1 = int((cx - bw/2) * w / self.input_size[0])
            y1 = int((cy - bh/2) * h / self.input_size[1])
            x2 = int((cx + bw/2) * w / self.input_size[0])
            y2 = int((cy + bh/2) * h / self.input_size[1])
            boxes.append([x1, y1, x2 - x1, y2 - y1])
            scores.append(score)
            class_ids.append(cid)
        # NMS expects [x,y,w,h]
        nms_boxes, nms_scores, nms_class_ids = self._nms(boxes, scores, class_ids)
        # Convert to [x1,y1,x2,y2]
        dets = []
        for (x, y, w0, h0), s, c in zip(nms_boxes, nms_scores, nms_class_ids):
            dets.append(Detection((x, y, x + w0, y + h0), s, c))
        return dets



