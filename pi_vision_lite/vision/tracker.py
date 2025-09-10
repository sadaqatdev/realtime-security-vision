from __future__ import annotations
from dataclasses import dataclass, field
from typing import List, Tuple
import numpy as np

@dataclass
class Track:
    id: int
    box: Tuple[int,int,int,int]
    hits: int = 0
    miss: int = 0

def _centroid(box):
    x1,y1,x2,y2 = box
    return ((x1+x2)/2.0, (y1+y2)/2.0)

class CentroidTracker:
    """Minimal centroid tracker: matches by nearest centroid within a threshold."""
    def __init__(self, max_miss: int = 10, max_dist: float = 80.0):
        self.max_miss = max_miss
        self.max_dist = max_dist
        self._next_id = 1
        self._tracks: list[Track] = []

    @property
    def tracks(self) -> List[Track]:
        return self._tracks

    def update(self, boxes: List[Tuple[int,int,int,int]]) -> List[Track]:
        if not self._tracks:
            for b in boxes:
                self._tracks.append(Track(self._next_id, b, hits=1))
                self._next_id += 1
            return self._tracks

        # Compute pairwise distances
        t_centroids = np.array([_centroid(t.box) for t in self._tracks])
        b_centroids = np.array([_centroid(b) for b in boxes]) if boxes else np.zeros((0,2))

        used_tracks, used_boxes = set(), set()
        if len(b_centroids):
            dists = np.linalg.norm(t_centroids[:,None,:] - b_centroids[None,:,:], axis=2)
            while True:
                idx = np.unravel_index(np.argmin(dists), dists.shape)
                ti, bi = int(idx[0]), int(idx[1])
                if ti in used_tracks or bi in used_boxes:
                    dists[ti, bi] = np.inf
                    if not np.isfinite(dists).any():
                        break
                    continue
                if dists[ti, bi] > self.max_dist:
                    break
                # match
                self._tracks[ti].box = boxes[bi]
                self._tracks[ti].hits += 1
                self._tracks[ti].miss = 0
                used_tracks.add(ti); used_boxes.add(bi)
                dists[ti, :] = np.inf
                dists[:, bi] = np.inf
                if not np.isfinite(dists).any():
                    break

        # Unmatched detections → new tracks
        for bi, b in enumerate(boxes):
            if bi not in used_boxes:
                self._tracks.append(Track(self._next_id, b, hits=1))
                self._next_id += 1

        # Unmatched tracks → miss++ / prune
        alive = []
        for ti, t in enumerate(self._tracks):
            if ti not in used_tracks and (len(boxes) == 0 or all(np.linalg.norm(np.array(_centroid(t.box)) - np.array(_centroid(b))) > self.max_dist for b in boxes)):
                t.miss += 1
            if t.miss <= self.max_miss:
                alive.append(t)
        self._tracks = alive
        return self._tracks
