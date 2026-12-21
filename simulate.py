"""Synthetic test bench: virtual cameras + virtual drones -> noisy 2D detections -> full pipeline.

Use it to (1) verify the software end-to-end before any camera is installed and
(2) see what accuracy to expect for a given camera layout / pixel noise.
"""
from __future__ import annotations
import math
import time
import numpy as np

from .camera import Camera
from .detector import Detection
from .pipeline import DronePipeline
from .alerts import ConsoleSink, Zone

DRONE_SIZE_M = 0.35


def default_scene():
    cams = []
    for name, pos in [("cam_sw", (-80, -60, 6)), ("cam_se", (90, -50, 8)), ("cam_n", (10, 110, 10))]:
        cams.append(dict(name=name, image_size=[1920, 1080], intrinsics={"hfov_deg": 60},
                         pose={"position": list(pos), "look_at": [0, 0, 40]}))

    def circler(t):
        a = t * 10.0 / 45.0
        return np.array([45 * math.cos(a), 45 * math.sin(a), 45 + 6 * math.sin(0.3 * t)])

    def shuttle(t):
        p0, p1 = np.array([-55.0, 25, 52]), np.array([55.0, -15, 40])
        return p0 + (p1 - p0) * (0.5 - 0.5 * math.cos(2 * math.pi * t / 80))

    def hoverer(t):
        return np.array([35 + 3 * math.sin(0.4 * t), 45 + 3 * math.cos(0.3 * t), 28 + 2 * math.sin(0.5 * t)])

    return cams, {"circler": circler, "shuttle": shuttle, "hoverer": hoverer}


def default_zones():
    return [Zone("warning_ring", "cylinder", "warning", center=[0, 0], radius=110, z_min=0, z_max=150),
            Zone("no_fly_core", "cylinder", "critical", center=[0, 0], radius=40, z_min=0, z_max=100)]


def run_simulation(seconds: float = 40, fps: int = 20, sigma_px: float = 1.0, dropout: float = 0.05,
                   clutter: float = 0.3, seed: int = 0, serve: bool = False, port: int = 8080,
                   quiet: bool = False) -> dict:
    rng = np.random.default_rng(seed)
    cam_cfgs, drones = default_scene()
    cams = [Camera.from_config(c) for c in cam_cfgs]
    pipe = DronePipeline(cams, origin=(0.0, 0.0, 0.0), sigma_px=sigma_px, zones=default_zones(),
                         sinks=[] if quiet else [ConsoleSink()])
    if serve:
        from .server import start_server
        start_server(pipe.state, "0.0.0.0", port)

    errs, per_gt, id_hits = [], {k: dict(n=0, ok=0, last=None, switches=0) for k in drones}, {}
    n_frames = None if seconds <= 0 else int(seconds * fps)
    k, t0 = 0, time.time()
    while n_frames is None or k < n_frames:
        t = k / fps
        gt = {n: f(t) for n, f in drones.items()}
        dets = {}
        for cam in cams:
            d = []
            for pos in gt.values():
                uv, front = cam.project(pos[None])
                if front[0] and cam.in_image(uv)[0] and rng.random() > dropout:
                    rng_m = float(np.linalg.norm(pos - cam.center))
                    size = max(2.0, cam.focal_px * DRONE_SIZE_M / rng_m)
                    u, v = uv[0] + rng.normal(0, sigma_px, 2)
                    d.append(Detection(float(u), float(v), size, size, 0.9))
            for _ in range(rng.poisson(clutter)):            # birds, noise blobs ...
                d.append(Detection(rng.uniform(0, 1920), rng.uniform(0, 1080), 6, 6, rng.uniform(.3, .6)))
            dets[cam.name] = d
        res = pipe.step(dets, t)

        if t > 2.5:                                          # evaluation after warm-up
            for name, g in gt.items():
                s = per_gt[name]
                s["n"] += 1
                if not res.tracks:
                    continue
                dist = [np.linalg.norm(np.array(tr["enu"]) - g) for tr in res.tracks]
                j = int(np.argmin(dist))
                if dist[j] < 8.0:
                    tr = res.tracks[j]
                    errs.append(np.array(tr["enu"]) - g)
                    s["ok"] += 1
                    id_hits.setdefault(tr["id"], 0)
                    id_hits[tr["id"]] += 1
                    if s["last"] is not None and s["last"] != tr["id"]:
                        s["switches"] += 1
                    s["last"] = tr["id"]
        k += 1
        if serve:
            time.sleep(max(0.0, t0 + k / fps - time.time()))

    E = np.array(errs) if errs else np.zeros((1, 3))
    e3 = np.linalg.norm(E, axis=1)
    all_ids = {tr.id for tr in pipe.tracker.tracks if tr.confirmed} | set(id_hits)
    metrics = {
        "rmse_3d_m": float(np.sqrt(np.mean(e3 ** 2))),
        "rmse_xyz_m": [float(x) for x in np.sqrt(np.mean(E ** 2, axis=0))],
        "p95_3d_m": float(np.percentile(e3, 95)),
        "continuity": {n: s["ok"] / max(s["n"], 1) for n, s in per_gt.items()},
        "id_switches": sum(s["switches"] for s in per_gt.values()),
        "false_track_ids": len(all_ids - set(id_hits)),
    }
    if not quiet:
        print("\n=== simulation accuracy (3 cameras, 3 drones, %.1f px noise) ===" % sigma_px)
        print(f"3D RMSE : {metrics['rmse_3d_m']:.2f} m   (x,y,z: "
              f"{metrics['rmse_xyz_m'][0]:.2f}, {metrics['rmse_xyz_m'][1]:.2f}, {metrics['rmse_xyz_m'][2]:.2f})")
        print(f"95th pct: {metrics['p95_3d_m']:.2f} m")
        print("tracked fraction:", {k: f"{v:.0%}" for k, v in metrics['continuity'].items()})
        print(f"ID switches: {metrics['id_switches']}   false track IDs: {metrics['false_track_ids']}")
    return metrics
