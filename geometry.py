"""Multi-view geometry: ray triangulation and cross-camera association.

Every detection becomes a 3D ray (camera centre + direction). Detections of the same
drone from different cameras give rays that (nearly) intersect; the intersection is the
drone's 3D position. With noisy pixels the rays are skew, so we solve the least-squares
point closest to all rays and also return its covariance.
"""
from __future__ import annotations
from dataclasses import dataclass, field
import numpy as np


@dataclass
class Ray:
    cam: int                 # camera index
    origin: np.ndarray
    direction: np.ndarray    # unit vector
    conf: float = 1.0


@dataclass
class Measurement:
    """One triangulated 3D point."""
    pos: np.ndarray                      # (3,) ENU metres
    cov: np.ndarray                      # (3,3) position covariance (m^2)
    cams: list = field(default_factory=list)   # indices of cameras that contributed
    rms: float = 0.0                     # RMS ray-to-point distance (m): consistency check
    conf: float = 1.0


def ray_ray_closest(o1, d1, o2, d2):
    """Closest approach of two rays. Returns (distance, s, t): params along each ray."""
    w0 = o1 - o2
    b = float(d1 @ d2)
    d = float(d1 @ w0)
    e = float(d2 @ w0)
    den = 1.0 - b * b
    if den < 1e-12:                      # parallel
        return float(np.linalg.norm(np.cross(w0, d1))), np.inf, np.inf
    s = (b * e - d) / den
    t = (e - b * d) / den
    return float(np.linalg.norm((o1 + s * d1) - (o2 + t * d2))), s, t


def triangulate(origins, dirs, sigma_ang: float = 0.001):
    """Least-squares intersection of N>=2 rays.

    Returns (point, per-ray residual distances, 3x3 covariance) or None if degenerate.
    `sigma_ang` is the angular noise (rad) of one ray ~= pixel_noise / focal_length; the
    resulting lateral noise grows linearly with range, which is why far drones are less
    accurate - the covariance captures that.
    """
    O = np.asarray(origins, float)
    D = np.asarray(dirs, float)
    mats = [np.eye(3) - np.outer(d, d) for d in D]
    A = sum(mats)
    if np.linalg.eigvalsh(A)[0] < 1e-9:
        return None
    x = np.linalg.solve(A, sum(m @ o for m, o in zip(mats, O)))
    # one re-weighting pass: closer cameras are more precise (lateral sigma ~ range)
    for _ in range(2):
        r = np.maximum(np.linalg.norm(x - O, axis=1), 1.0)
        w = 1.0 / (r * sigma_ang) ** 2
        Aw = sum(wi * m for wi, m in zip(w, mats))
        x = np.linalg.solve(Aw, sum(wi * m @ o for wi, m, o in zip(w, mats, O)))
    r = np.maximum(np.linalg.norm(x - O, axis=1), 1.0)
    w = 1.0 / (r * sigma_ang) ** 2
    cov = np.linalg.inv(sum(wi * m for wi, m in zip(w, mats)))
    res = np.array([np.linalg.norm(m @ (x - o)) for m, o in zip(mats, O)])
    return x, res, cov


def associate(rays: list[Ray], gate_base_m: float = 1.0, gate_rel: float = 0.012,
              min_cams: int = 2, min_angle_deg: float = 3.0,
              sigma_ang: float = 0.001) -> list[Measurement]:
    """Group rays from different cameras that see the same drone and triangulate each group.

    Greedy agglomerative matching: rays are paired by closest approach (smallest first);
    groups grow while (a) each camera contributes at most one ray, (b) every ray stays
    within the range-scaled gate of the fused point.
    """
    n = len(rays)
    if n < min_cams:
        return []
    cos_min = np.cos(np.radians(min_angle_deg))
    cands = []
    for i in range(n):
        for j in range(i + 1, n):
            a, b = rays[i], rays[j]
            if a.cam == b.cam:
                continue
            dist, s, t = ray_ray_closest(a.origin, a.direction, b.origin, b.direction)
            if not (s > 0 and t > 0):
                continue                  # intersection behind a camera
            gate = gate_base_m + gate_rel * 0.5 * (s + t)
            if dist < gate and abs(float(a.direction @ b.direction)) < cos_min:
                cands.append((dist / gate, i, j))
    cands.sort()

    group_of = list(range(n))
    members = {i: [i] for i in range(n)}
    sols = {}
    for _, i, j in cands:
        gi, gj = group_of[i], group_of[j]
        if gi == gj:
            continue
        merged = members[gi] + members[gj]
        cams = [rays[m].cam for m in merged]
        if len(set(cams)) != len(cams):
            continue
        sol = triangulate([rays[m].origin for m in merged],
                          [rays[m].direction for m in merged], sigma_ang)
        if sol is None:
            continue
        x, res, _ = sol
        ranges = np.array([np.linalg.norm(x - rays[m].origin) for m in merged])
        if np.any(res > gate_base_m + gate_rel * ranges):
            continue
        members[gi] = merged
        del members[gj]
        for m in merged:
            group_of[m] = gi
        sols[gi] = sol
        sols.pop(gj, None)

    out = []
    for g, ms in members.items():
        if len({rays[m].cam for m in ms}) < min_cams:
            continue
        x, res, cov = sols.get(g) or triangulate(
            [rays[m].origin for m in ms], [rays[m].direction for m in ms], sigma_ang)
        out.append(Measurement(pos=x, cov=cov, cams=sorted(rays[m].cam for m in ms),
                               rms=float(np.sqrt(np.mean(res ** 2))),
                               conf=float(np.mean([rays[m].conf for m in ms]))))
    return out
