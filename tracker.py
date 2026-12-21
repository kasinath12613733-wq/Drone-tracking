"""3D multi-target tracker: constant-velocity Kalman filter per drone.

Takes triangulated measurements (position + covariance) every frame and produces smooth
tracks with persistent IDs, velocity, heading, and an uncertainty estimate.
"""
from __future__ import annotations
from collections import deque
import numpy as np
from scipy.optimize import linear_sum_assignment

_H = np.hstack([np.eye(3), np.zeros((3, 3))])


class Track:
    _next_id = 1

    def __init__(self, z, cov, t, cams, cfg):
        self.id = Track._next_id
        Track._next_id += 1
        self.cfg = cfg
        self.x = np.r_[np.asarray(z, float), 0.0, 0.0, 0.0]
        self.P = np.zeros((6, 6))
        self.P[:3, :3] = cov + np.eye(3) * cfg["meas_floor_m"] ** 2
        self.P[3:, 3:] = np.eye(3) * cfg["init_vel_sigma"] ** 2
        self.t = t
        self.t_created = t
        self.t_meas = t
        self.hits = 1
        self.confirmed = False
        self.cams = list(cams)
        self.history = deque(maxlen=200)

    # -- filter ---------------------------------------------------------
    def predict(self, t):
        dt = t - self.t
        if dt <= 0:
            return
        F = np.eye(6)
        F[:3, 3:] = np.eye(3) * dt
        q = self.cfg["accel_sigma"] ** 2
        Qb = q * np.array([[dt ** 3 / 3, dt ** 2 / 2], [dt ** 2 / 2, dt]])
        Q = np.zeros((6, 6))
        for k in range(3):
            Q[np.ix_([k, k + 3], [k, k + 3])] = Qb
        self.x = F @ self.x
        self.P = F @ self.P @ F.T + Q
        self.t = t

    def innovation(self, z, cov):
        R = cov + np.eye(3) * self.cfg["meas_floor_m"] ** 2
        S = _H @ self.P @ _H.T + R
        y = np.asarray(z, float) - _H @ self.x
        return y, S, R

    def update(self, z, cov, t, cams):
        y, S, R = self.innovation(z, cov)
        K = self.P @ _H.T @ np.linalg.inv(S)
        self.x = self.x + K @ y
        I_KH = np.eye(6) - K @ _H
        self.P = I_KH @ self.P @ I_KH.T + K @ R @ K.T      # Joseph form
        self.t_meas = t
        self.hits += 1
        self.cams = list(cams)

    # -- derived --------------------------------------------------------
    @property
    def pos(self):
        return self.x[:3]

    @property
    def vel(self):
        return self.x[3:]


class Tracker3D:
    def __init__(self, accel_sigma=4.0, meas_floor_m=0.3, init_vel_sigma=15.0,
                 gate_chi2=20.0, confirm_hits=3, tentative_timeout_s=0.6, max_coast_s=2.0):
        self.cfg = dict(accel_sigma=accel_sigma, meas_floor_m=meas_floor_m,
                        init_vel_sigma=init_vel_sigma)
        self.gate = gate_chi2
        self.confirm_hits = confirm_hits
        self.tentative_timeout = tentative_timeout_s
        self.max_coast = max_coast_s
        self.tracks: list[Track] = []

    def update(self, measurements, t):
        for tr in self.tracks:
            tr.predict(t)

        matched_tracks, matched_meas = set(), set()
        if self.tracks and measurements:
            cost = np.full((len(self.tracks), len(measurements)), 1e6)
            for i, tr in enumerate(self.tracks):
                for j, m in enumerate(measurements):
                    y, S, _ = tr.innovation(m.pos, m.cov)
                    d2 = float(y @ np.linalg.solve(S, y))
                    if d2 < self.gate:
                        cost[i, j] = d2
            for i, j in zip(*linear_sum_assignment(cost)):
                if cost[i, j] < self.gate:
                    m = measurements[j]
                    self.tracks[i].update(m.pos, m.cov, t, m.cams)
                    matched_tracks.add(i)
                    matched_meas.add(j)

        for j, m in enumerate(measurements):
            if j not in matched_meas:
                self.tracks.append(Track(m.pos, m.cov, t, m.cams, self.cfg))

        keep = []
        for tr in self.tracks:
            if not tr.confirmed and tr.hits >= self.confirm_hits:
                tr.confirmed = True
            silent = t - tr.t_meas
            limit = self.max_coast if tr.confirmed else self.tentative_timeout
            if silent <= limit:
                keep.append(tr)
        self.tracks = keep
        for tr in self.tracks:
            if tr.confirmed:
                tr.history.append((t, *tr.pos))
        return [tr for tr in self.tracks if tr.confirmed]
