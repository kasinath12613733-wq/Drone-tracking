"""Camera calibration helpers.

1) intrinsics  - from photos of a printed checkerboard (focal length + lens distortion)
2) extrinsics  - camera position/orientation in your ENU site frame, from surveyed landmarks
                 (points with known world coordinates that you can click in the image)
Accuracy of the final 3D positions is limited mostly by how well you do these two steps.
"""
from __future__ import annotations
import glob
import numpy as np
import cv2


def calibrate_intrinsics(image_glob: str, cols: int, rows: int, square_m: float) -> dict:
    """cols/rows = number of INNER corners of the checkerboard."""
    objp = np.zeros((rows * cols, 3), np.float32)
    objp[:, :2] = np.mgrid[0:cols, 0:rows].T.reshape(-1, 2) * square_m
    obj, img, size = [], [], None
    crit = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 40, 1e-4)
    for path in sorted(glob.glob(image_glob)):
        gray = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
        if gray is None:
            continue
        size = gray.shape[::-1]
        ok, corners = cv2.findChessboardCorners(gray, (cols, rows))
        if ok:
            obj.append(objp)
            img.append(cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), crit))
    if len(obj) < 8:
        raise RuntimeError(f"only {len(obj)} usable images; need >= 8 (aim for 15-25, varied angles)")
    rms, K, dist, _, _ = cv2.calibrateCamera(obj, img, size, None, None)
    return {"image_size": list(size), "rms_px": float(rms),
            "intrinsics": {"fx": float(K[0, 0]), "fy": float(K[1, 1]), "cx": float(K[0, 2]),
                           "cy": float(K[1, 2]), "dist": [float(x) for x in dist.ravel()[:5]]}}


def calibrate_extrinsics(landmarks_csv: str, K: np.ndarray, dist: np.ndarray) -> dict:
    """CSV columns: X,Y,Z,u,v  (world ENU metres, pixel coordinates). Needs >= 6 well-spread points."""
    data = np.loadtxt(landmarks_csv, delimiter=",", ndmin=2, comments="#")
    world, pix = data[:, :3].astype(np.float64), data[:, 3:5].astype(np.float64)
    if len(world) < 6:
        raise RuntimeError("need at least 6 landmarks (more, and spread out in depth, is better)")
    ok, rvec, tvec, inl = cv2.solvePnPRansac(world, pix, K, dist, reprojectionError=4.0,
                                             flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok:
        raise RuntimeError("solvePnP failed - check landmark correspondences")
    idx = inl.ravel() if inl is not None else np.arange(len(world))
    rvec, tvec = cv2.solvePnPRefineLM(world[idx], pix[idx], K, dist, rvec, tvec)
    proj, _ = cv2.projectPoints(world, rvec, tvec, K, dist)
    err = np.linalg.norm(proj.reshape(-1, 2) - pix, axis=1)
    R, _ = cv2.Rodrigues(rvec)
    return {"rvec": [float(x) for x in rvec.ravel()], "tvec": [float(x) for x in tvec.ravel()],
            "camera_position_enu": [float(x) for x in (-R.T @ tvec).ravel()],
            "reproj_err_px": {"mean": float(err.mean()), "max": float(err.max())},
            "inliers": f"{len(idx)}/{len(world)}"}
