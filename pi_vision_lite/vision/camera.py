from __future__ import annotations
import cv2

class Camera:
    """Simple camera wrapper around OpenCV VideoCapture."""
    def __init__(self, source: int | str = 0, width: int | None = None, height: int | None = None):
        self.cap = cv2.VideoCapture(source)
        if width is not None:  self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        if height is not None: self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        if not self.cap.isOpened():
            raise RuntimeError(f"Cannot open source: {source}")

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            raise RuntimeError("Camera read failed")
        return frame

    def release(self):
        try:
            self.cap.release()
        except Exception:
            pass
