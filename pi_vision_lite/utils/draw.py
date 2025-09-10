from typing import List, Tuple
import cv2
import numpy as np

def draw_boxes(
    frame: np.ndarray,
    boxes: List[Tuple[int,int,int,int]],
    scores: List[float],
    class_ids: List[int],
    labels: List[str],
    ids: List[int] | None = None,
    score_thr: float = 0.25,
) -> np.ndarray:
    h, w = frame.shape[:2]
    for i, (x1, y1, x2, y2) in enumerate(boxes):
        if scores[i] < score_thr:
            continue
        clr = (0, 255, 0)
        cv2.rectangle(frame, (x1, y1), (x2, y2), clr, 2)
        cls = labels[class_ids[i]] if 0 <= class_ids[i] < len(labels) else str(class_ids[i])
        tag = f"{cls} {scores[i]:.2f}"
        if ids is not None:
            tag = f"ID {ids[i]} | " + tag
        (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        g_y = y1 - 6 if y1 - 6 > 10 else y1 + 15
        cv2.rectangle(frame, (x1, g_y - th - 4), (x1 + tw + 4, g_y), clr, -1)
        cv2.putText(frame, tag, (x1 + 2, g_y - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0,0,0), 1, cv2.LINE_AA)
    return frame
