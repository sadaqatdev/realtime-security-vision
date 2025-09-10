from __future__ import annotations
import time
from pathlib import Path

class IntrusionDetector:
    """
    Intrusion detection & alerting system.

    Rules:
      - Alert if a specific class (e.g., 'person') is detected in a restricted zone.
      - Alert if any detection occurs outside allowed hours.
    """

    def __init__(self,
                 restricted_zone: tuple[int,int,int,int] | None = None,
                 log_path: str = "alerts.log",
                 alert_classes: list[str] = ["person"],
                 active_hours: tuple[int,int] = (6, 22)):
        self.zone = restricted_zone
        self.log_path = Path(log_path)
        self.alert_classes = set(alert_classes)
        self.start_h, self.end_h = active_hours

    def check(self, detections, labels: list[str]) -> list[str]:
        now_h = time.localtime().tm_hour
        alerts = []
        for d in detections:
            cls = labels[d.class_id] if d.class_id < len(labels) else str(d.class_id)
            if cls not in self.alert_classes:
                continue
            if not (self.start_h <= now_h <= self.end_h):
                alerts.append(f"⚠️ Intrusion after hours: {cls}")
            if self.zone:
                x1,y1,x2,y2 = d.box
                zx1,zy1,zx2,zy2 = self.zone
                if x1 > zx1 and y1 > zy1 and x2 < zx2 and y2 < zy2:
                    alerts.append(f"🚨 {cls} entered restricted zone")
        for a in alerts:
            self._log(a)
        return alerts

    def _log(self, msg: str):
        ts = time.strftime("%Y-%m-%d %H:%M:%S")
        with self.log_path.open("a") as f:
            f.write(f"[{ts}] {msg}\n")
        print(msg)
