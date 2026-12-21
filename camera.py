"""Pinhole camera model with lens distortion, world<->pixel mapping."""
from __future__ import annotations
from dataclasses import dataclass
import numpy as np
import cv2


def look_at_rotation(position, target, up=(0.0, 0.0, 1.0)) -> np.ndarray:
    """World->camera rotation for a camera at `position` looking at `target`.

    Camera frame follows OpenCV: x right, y down, z forward. World is ENU.
    """
    p = np.asarray(position, float)
    f = np.asarray(target, float) - p
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, float))
    if np.linalg.norm(r) < 1e-9:
        raise ValueError("camera looks parallel to the up vector")
    r /= np.linalg.norm(r)
    d = np.cross(f, r)
    return np.vstack([r, d, f])


@dataclass
class Camera:
    name: str
    K: np.ndarray            # 3x3 intrinsics
    dist: np.ndarray         # distortion coefficients
    R: np.ndarray            # world -> camera rotation (3x3)
    t: np.ndarray            # world -> camera translation (3,)
    image_size: tuple        # (width, height)

    # ---- derived ----
    @property
    def center(self) -> np.ndarray:
        """Camera optical centre in world coordinates."""
        return -self.R.T @ self.t

    @property
    def forward(self) -> np.ndarray:
        return self.R[2]

    @property
    def focal_px(self) -> float:
        return float((self.K[0, 0] + self.K[1, 1]) / 2)

    # ---- projection ----
    def project(self, pts_world):
        """World points (N,3) -> (pixels (N,2), in_front mask (N,))."""
        pts = np.atleast_2d(np.asarray(pts_world, float))
        rvec, _ = cv2.Rodrigues(self.R)
        uv, _ = cv2.projectPoints(pts.reshape(-1, 1, 3), rvec,
                                  self.t.reshape(3, 1), self.K, self.dist)
        cam = pts @ self.R.T + self.t
        return uv.reshape(-1, 2), cam[:, 2] > 0.1

    def in_image(self, uv: np.ndarray) -> np.ndarray:
        w, h = self.image_size
        return (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)

    def pixel_to_ray(self, uv) -> np.ndarray:
        """Pixels (N,2) -> unit direction vectors in world frame (N,3). Origin is `center`."""
        pts = np.asarray(uv, float).reshape(-1, 1, 2)
        n = cv2.undistortPoints(pts, self.K, self.dist).reshape(-1, 2)
        d_cam = np.hstack([n, np.ones((len(n), 1))])
        d_cam /= np.linalg.norm(d_cam, axis=1, keepdims=True)
        return d_cam @ self.R   # == (R^T d)^T

    # ---- construction ----
    @classmethod
    def from_config(cls, cfg: dict) -> "Camera":
        w, h = cfg["image_size"]
        intr = cfg["intrinsics"]
        if "fx" in intr:
            fx = float(intr["fx"]); fy = float(intr.get("fy", fx))
            cx = float(intr.get("cx", w / 2)); cy = float(intr.get("cy", h / 2))
        else:
            fx = fy = (w / 2) / np.tan(np.radians(intr["hfov_deg"]) / 2)
            cx, cy = w / 2, h / 2
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1.0]])
        dist = np.array(intr.get("dist", [0, 0, 0, 0, 0]), float)
        pose = cfg["pose"]
        if "position" in pose:
            R = look_at_rotation(pose["position"], pose["look_at"])
            t = -R @ np.asarray(pose["position"], float)
        else:
            R, _ = cv2.Rodrigues(np.asarray(pose["rvec"], float).reshape(3, 1))
            t = np.asarray(pose["tvec"], float)
        return cls(cfg["name"], K, dist, R, t, (int(w), int(h)))
