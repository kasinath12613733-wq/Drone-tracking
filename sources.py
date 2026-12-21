"""Video sources: live streams (RTSP / USB / index) and video files."""
from __future__ import annotations
import os
import threading
import time
import cv2


class LiveStream:
    """Reads a camera in a background thread and always exposes the newest frame."""

    def __init__(self, src, name=""):
        self.src, self.name = src, name
        self._frame, self._ts, self._seq = None, 0.0, 0
        self._lock = threading.Lock()
        self._stop = False
        threading.Thread(target=self._loop, daemon=True).start()

    def _loop(self):
        while not self._stop:
            cap = cv2.VideoCapture(self.src)
            while not self._stop and cap.isOpened():
                ok, frame = cap.read()
                if not ok:
                    break
                with self._lock:
                    self._frame, self._ts, self._seq = frame, time.time(), self._seq + 1
            cap.release()
            if not self._stop:
                print(f"[{self.name}] stream lost, reconnecting...")
                time.sleep(2)

    def read(self):
        with self._lock:
            return (self._frame, self._ts) if self._frame is not None else (None, 0.0)

    def close(self):
        self._stop = True


class FileStream:
    """Sequential video-file reader; timestamps come from the frame index (replay mode)."""

    def __init__(self, path, name=""):
        self.cap = cv2.VideoCapture(path)
        self.fps = self.cap.get(cv2.CAP_PROP_FPS) or 25.0
        self.idx = 0

    def read(self):
        ok, frame = self.cap.read()
        if not ok:
            return None, None
        ts = self.idx / self.fps
        self.idx += 1
        return frame, ts

    def close(self):
        self.cap.release()


def open_source(src, name=""):
    if isinstance(src, str) and os.path.isfile(src):
        return FileStream(src, name)
    return LiveStream(src, name)
