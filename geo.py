"""Local ENU <-> WGS84 lat/lon/alt conversion (no external dependencies).

World frame used everywhere in this project (ENU, metres):
    x = East, y = North, z = Up, origin = your site reference point.
"""
from __future__ import annotations
import math
import numpy as np

_A = 6378137.0
_F = 1 / 298.257223563
_E2 = _F * (2 - _F)


def lla_to_ecef(lat_deg: float, lon_deg: float, alt_m: float) -> np.ndarray:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    n = _A / math.sqrt(1 - _E2 * math.sin(lat) ** 2)
    return np.array([
        (n + alt_m) * math.cos(lat) * math.cos(lon),
        (n + alt_m) * math.cos(lat) * math.sin(lon),
        (n * (1 - _E2) + alt_m) * math.sin(lat),
    ])


def ecef_to_lla(x: float, y: float, z: float) -> tuple[float, float, float]:
    lon = math.atan2(y, x)
    p = math.hypot(x, y)
    lat = math.atan2(z, p * (1 - _E2))
    alt = 0.0
    for _ in range(6):
        n = _A / math.sqrt(1 - _E2 * math.sin(lat) ** 2)
        alt = p / math.cos(lat) - n
        lat = math.atan2(z, p * (1 - _E2 * n / (n + alt)))
    return math.degrees(lat), math.degrees(lon), alt


def _enu_axes(lat_deg: float, lon_deg: float) -> np.ndarray:
    lat, lon = math.radians(lat_deg), math.radians(lon_deg)
    e = [-math.sin(lon), math.cos(lon), 0.0]
    n = [-math.sin(lat) * math.cos(lon), -math.sin(lat) * math.sin(lon), math.cos(lat)]
    u = [math.cos(lat) * math.cos(lon), math.cos(lat) * math.sin(lon), math.sin(lat)]
    return np.array([e, n, u])  # rows: ECEF -> ENU rotation


def enu_to_lla(origin: tuple[float, float, float], enu) -> tuple[float, float, float]:
    rot = _enu_axes(origin[0], origin[1])
    ecef = lla_to_ecef(*origin) + rot.T @ np.asarray(enu, float)
    return ecef_to_lla(*ecef)


def lla_to_enu(origin: tuple[float, float, float], lla) -> np.ndarray:
    rot = _enu_axes(origin[0], origin[1])
    return rot @ (lla_to_ecef(*lla) - lla_to_ecef(*origin))
