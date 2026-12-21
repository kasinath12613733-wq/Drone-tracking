"""End-to-end fusion: 2D detections from N cameras -> 3D tracks -> alerts."""
from __future__ import annotations
import math
import threading
from collections import deque
from dataclasses import dataclass
import numpy as np

from .camera import Camera
from .geo import enu_to_lla
from .geometry import Ray, associate
from .tracker import Tracker3D
from .alerts import (AlertManager, Zone, ConsoleSink, JsonlSink, WebhookSink,
                     TelegramSink, EmailSink, SoundSink)


@dataclass
class FrameResult:
    t: float
    tracks: list          # confirmed track snapshots (dicts, JSON-friendly)
    measurements: list    # raw triangulated points this frame (dicts)
    events: list
    n_detections: dict    # camera name -> number of 2D detections


class SharedState:
    """Thread-safe latest result, read by the web viewer."""

    def __init__(self, static: dict):
        self.lock = threading.Lock()
        self.static = static
        self.latest = {"t": 0.0, "tracks": [], "measurements": [], "n_detections": {}}
        self.events = deque(maxlen=60)

    def publish(self, res: FrameResult):
        with self.lock:
            self.latest = {"t": res.t, "tracks": res.tracks, "measurements": res.measurements,
                           "n_detections": res.n_detections}
            for e in res.events:
                if e["type"] != "drone_lost":
                    self.events.appendleft(e)

    def snapshot(self) -> dict:
        with self.lock:
            return {**self.static, **self.latest, "events": list(self.events)}


class DronePipeline:
    def __init__(self, cameras: list[Camera], origin=(0.0, 0.0, 0.0), sigma_px: float = 1.5,
                 fusion: dict | None = None, tracker: dict | None = None,
                 zones: list[Zone] | None = None, sinks: list | None = None,
                 new_drone_range_m: float = 1e9):
        self.cameras = cameras
        self.origin = tuple(origin)
        self.sigma_px = sigma_px
        self.fusion = fusion or {}
        self.tracker = Tracker3D(**(tracker or {}))
        self.alerts = AlertManager(zones or [], sinks or [], new_drone_range_m)
        self.state = SharedState({
            "cameras": [{"name": c.name, "pos": c.center.tolist(), "dir": c.forward.tolist()}
                        for c in cameras],
            "zones": [z.to_dict() for z in (zones or [])],
            "origin": list(self.origin),
        })

    def step(self, detections: dict, t: float) -> FrameResult:
        """detections: {camera_name: [Detection, ...]} for the same instant `t` (seconds)."""
        rays = []
        for ci, cam in enumerate(self.cameras):
            dets = detections.get(cam.name) or []
            if not dets:
                continue
            dirs = cam.pixel_to_ray([[d.u, d.v] for d in dets])
            for d, dr in zip(dets, dirs):
                rays.append(Ray(ci, cam.center, dr, d.conf))
        sigma_ang = self.sigma_px / np.mean([c.focal_px for c in self.cameras])
        meas = associate(rays, sigma_ang=sigma_ang, **self.fusion)
        confirmed = self.tracker.update(meas, t)
        snaps = [self._snapshot(tr, t) for tr in confirmed]
        events = self.alerts.process(snaps)
        res = FrameResult(
            t=t, tracks=snaps, events=events,
            measurements=[{"enu": m.pos.tolist(), "cams": [self.cameras[i].name for i in m.cams],
                           "rms_m": m.rms} for m in meas],
            n_detections={c.name: len(detections.get(c.name) or []) for c in self.cameras})
        self.state.publish(res)
        return res

    def _snapshot(self, tr, t) -> dict:
        p, v = tr.pos, tr.vel
        speed = float(np.linalg.norm(v))
        return {
            "id": tr.id, "t": t,
            "enu": [float(x) for x in p],
            "lla": [float(x) for x in enu_to_lla(self.origin, p)],
            "vel": [float(x) for x in v],
            "speed_mps": speed,
            "heading_deg": (math.degrees(math.atan2(v[0], v[1])) % 360) if speed > 0.5 else None,
            "climb_mps": float(v[2]),
            "sigma_m": [float(x) for x in np.sqrt(np.diag(tr.P)[:3])],
            "range_m": float(np.linalg.norm(p)),
            "cams": [self.cameras[i].name for i in tr.cams],
            "coasting": bool(tr.t_meas < t - 1e-9),
            "age_s": float(t - tr.t_created),
        }


def build_sinks(acfg: dict) -> list:
    sinks = []
    if acfg.get("console", True):
        sinks.append(ConsoleSink())
    if acfg.get("jsonl"):
        sinks.append(JsonlSink(acfg["jsonl"]))
    if acfg.get("webhook_url"):
        sinks.append(WebhookSink(acfg["webhook_url"]))
    if acfg.get("telegram"):
        sinks.append(TelegramSink(**acfg["telegram"]))
    if acfg.get("email"):
        sinks.append(EmailSink(**acfg["email"]))
    if acfg.get("sound"):
        sinks.append(SoundSink(**(acfg["sound"] if isinstance(acfg["sound"], dict) else {})))
    return sinks


def build_zones(zcfgs: list) -> list[Zone]:
    out = []
    for z in zcfgs or []:
        z = dict(z)
        out.append(Zone(z.pop("name"), z.pop("kind"), z.pop("level", "warning"), **z))
    return out


def build_pipeline(cfg: dict) -> DronePipeline:
    cams = [Camera.from_config(c) for c in cfg["cameras"]]
    o = cfg.get("site", {}).get("origin", {})
    origin = (o.get("lat", 0.0), o.get("lon", 0.0), o.get("alt_m", 0.0))
    return DronePipeline(
        cams, origin, sigma_px=cfg.get("sigma_px", 1.5),
        fusion=cfg.get("fusion"), tracker=cfg.get("tracker"),
        zones=build_zones(cfg.get("zones")), sinks=build_sinks(cfg.get("alerts", {})),
        new_drone_range_m=cfg.get("new_drone_range_m", 1e9))
