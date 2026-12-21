"""Alert zones and notification sinks."""
from __future__ import annotations
import json
import math
import threading
import time
import urllib.request
import numpy as np


class Zone:
    """A 3D volume. kinds: sphere | cylinder | polygon (all in ENU metres)."""

    def __init__(self, name: str, kind: str, level: str = "warning", **p):
        self.name, self.kind, self.level, self.p = name, kind, level, p

    def contains(self, pos) -> bool:
        x, y, z = (float(v) for v in pos)
        p = self.p
        if self.kind == "sphere":
            c = p["center"]
            return math.dist((x, y, z), c) <= p["radius"]
        zmin, zmax = p.get("z_min", -1e9), p.get("z_max", 1e9)
        if not (zmin <= z <= zmax):
            return False
        if self.kind == "cylinder":
            c = p["center"]
            return math.hypot(x - c[0], y - c[1]) <= p["radius"]
        if self.kind == "polygon":
            return _in_polygon(x, y, p["points"])
        raise ValueError(f"unknown zone kind {self.kind}")

    def to_dict(self):
        return {"name": self.name, "kind": self.kind, "level": self.level, **self.p}


def _in_polygon(x, y, pts) -> bool:
    inside = False
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        if (y1 > y) != (y2 > y) and x < (x2 - x1) * (y - y1) / (y2 - y1) + x1:
            inside = not inside
    return inside


# ---------------------------------------------------------------- sinks
class ConsoleSink:
    def __call__(self, ev):
        e, n, u = ev["enu"]
        zone = f" zone={ev['zone']}" if ev.get("zone") else ""
        print(f"[ALERT {ev['level'].upper():8s}] {ev['type']:11s} drone#{ev['track_id']}{zone} "
              f"E={e:.1f} N={n:.1f} Up={u:.1f} m  speed={ev['speed_mps']:.1f} m/s "
              f"range={ev['range_m']:.0f} m")


class JsonlSink:
    def __init__(self, path):
        self.path = path

    def __call__(self, ev):
        with open(self.path, "a") as f:
            f.write(json.dumps(ev) + "\n")


def _post(url, payload):
    req = urllib.request.Request(url, json.dumps(payload).encode(),
                                 {"Content-Type": "application/json"})
    try:
        urllib.request.urlopen(req, timeout=5).read()
    except Exception as e:  # never let a notification failure kill the pipeline
        print(f"[alerts] notification failed: {e}")


class WebhookSink:
    def __init__(self, url):
        self.url = url

    def __call__(self, ev):
        threading.Thread(target=_post, args=(self.url, ev), daemon=True).start()


class TelegramSink:
    def __init__(self, bot_token, chat_id, min_level="warning"):
        self.url = f"https://api.telegram.org/bot{bot_token}/sendMessage"
        self.chat_id = chat_id

    def __call__(self, ev):
        lla = ev["lla"]
        text = (f"Drone #{ev['track_id']} {ev['type']}"
                + (f" in zone '{ev['zone']}'" if ev.get("zone") else "")
                + f"\nPosition: {lla[0]:.6f}, {lla[1]:.6f}, alt {lla[2]:.0f} m"
                + f"\nRange {ev['range_m']:.0f} m, speed {ev['speed_mps']:.1f} m/s")
        threading.Thread(target=_post, args=(self.url, {"chat_id": self.chat_id, "text": text}),
                         daemon=True).start()


# ---------------------------------------------------------------- manager
class AlertManager:
    """Turns track snapshots into discrete events (new drone, zone enter/exit, lost)."""

    def __init__(self, zones: list[Zone], sinks: list, new_drone_range_m: float = 1e9):
        self.zones, self.sinks = zones, sinks
        self.new_range = new_drone_range_m
        self.seen: set = set()
        self.inside: set = set()

    def _event(self, typ, snap, zone=None, level="info"):
        return {"type": typ, "level": zone.level if zone else level, "time": snap["t"],
                "wall_time": time.time(), "track_id": snap["id"],
                "zone": zone.name if zone else None, "enu": snap["enu"], "lla": snap["lla"],
                "speed_mps": snap["speed_mps"], "range_m": snap["range_m"]}

    def process(self, snaps: list[dict]) -> list[dict]:
        events = []
        ids = {s["id"] for s in snaps}
        for s in snaps:
            if s["id"] not in self.seen and s["range_m"] <= self.new_range:
                self.seen.add(s["id"])
                events.append(self._event("new_drone", s))
            for z in self.zones:
                key = (s["id"], z.name)
                inside = z.contains(s["enu"])
                if inside and key not in self.inside:
                    self.inside.add(key)
                    events.append(self._event("zone_enter", s, z))
                elif not inside and key in self.inside:
                    self.inside.discard(key)
                    events.append(self._event("zone_exit", s, z))
        for gone in list(self.seen - ids):
            self.seen.discard(gone)
            self.inside = {k for k in self.inside if k[0] != gone}
            events.append({"type": "drone_lost", "level": "info", "time": None,
                           "wall_time": time.time(), "track_id": gone, "zone": None,
                           "enu": [0, 0, 0], "lla": [0, 0, 0], "speed_mps": 0.0, "range_m": 0.0})
        for ev in events:
            for sink in self.sinks:
                if ev["type"] != "drone_lost":
                    sink(ev)
        return events


# ====================================================================== email + sound
_LEVELS = {"info": 0, "warning": 1, "critical": 2}


def _wanted(ev, min_rank):
    """Alert on drones entering zones (and new drones if min_level is 'info')."""
    if ev.get("type") in ("zone_exit", "drone_lost"):
        return False
    return _LEVELS.get(ev.get("level", "info"), 0) >= min_rank


class SoundSink:
    """Beeps on this computer: 1 beep = warning zone, 3 beeps = critical zone."""

    def __init__(self, min_level="warning"):
        self.min_rank = _LEVELS.get(min_level, 1)

    def __call__(self, ev):
        if _wanted(ev, self.min_rank):
            n = 3 if ev.get("level") == "critical" else 1
            threading.Thread(target=self.beep, args=(n,), daemon=True).start()

    @staticmethod
    def beep(n=1):
        try:
            import winsound
            for _ in range(n):
                winsound.Beep(1000, 300)
                time.sleep(0.1)
        except ImportError:
            print("\a" * n, end="", flush=True)


class EmailSink:
    """Sends an email when a drone enters an alert zone (SMTP; Gmail needs an App Password)."""

    def __init__(self, smtp_host, username, password, to, smtp_port=587, sender=None,
                 min_level="warning"):
        self.host, self.port = smtp_host, int(smtp_port)
        self.user, self.pw = username, str(password).replace(" ", "")
        self.to = [to] if isinstance(to, str) else list(to)
        self.sender = sender or username
        self.min_rank = _LEVELS.get(min_level, 1)

    def build(self, ev):
        from email.message import EmailMessage
        what = (f"entered {ev['zone']}" if ev.get("zone") else "detected")
        lat, lon, alt = ev["lla"]
        e, n, u = ev["enu"]
        lines = [f"Drone #{ev['track_id']} {what}.", "",
                 f"Position (metres from site origin): East {e:.1f}, North {n:.1f}, Up {u:.1f}",
                 f"Latitude/longitude: {lat:.6f}, {lon:.6f}   altitude {alt:.0f} m",
                 f"Distance from site centre: {ev['range_m']:.0f} m",
                 f"Speed: {ev['speed_mps']:.1f} m/s",
                 f"Time: {time.strftime('%Y-%m-%d %H:%M:%S', time.localtime(ev.get('wall_time', time.time())))}"]
        if abs(lat) > 0.01 or abs(lon) > 0.01:
            lines += ["", f"Map: https://www.google.com/maps?q={lat:.6f},{lon:.6f}"]
        msg = EmailMessage()
        msg["Subject"] = f"[drone3d] {ev.get('level', 'info').upper()}: drone #{ev['track_id']} {what}"
        msg["From"], msg["To"] = self.sender, ", ".join(self.to)
        msg.set_content("\n".join(lines))
        return msg

    def send_sync(self, ev):
        import smtplib
        import ssl
        msg = self.build(ev)
        ctx = ssl.create_default_context()
        if self.port == 465:
            with smtplib.SMTP_SSL(self.host, self.port, timeout=20, context=ctx) as s:
                s.login(self.user, self.pw)
                s.send_message(msg)
        else:
            with smtplib.SMTP(self.host, self.port, timeout=20) as s:
                s.starttls(context=ctx)
                s.login(self.user, self.pw)
                s.send_message(msg)

    def __call__(self, ev):
        if _wanted(ev, self.min_rank):
            threading.Thread(target=self._safe, args=(ev,), daemon=True).start()

    def _safe(self, ev):
        try:
            self.send_sync(ev)
        except Exception as e:      # a failed email must never stop the detector
            print(f"[alerts] email failed: {e}")
