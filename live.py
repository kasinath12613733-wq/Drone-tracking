"""Run the pipeline on real camera feeds (or recorded video files)."""
from __future__ import annotations
import time
from concurrent.futures import ThreadPoolExecutor
import cv2
import numpy as np

from .detector import build_detector
from .pipeline import build_pipeline
from .sources import FileStream, open_source


def run_live(cfg: dict, serve: bool = True, show: bool = False):
    pipe = build_pipeline(cfg)
    names = [c.name for c in pipe.cameras]
    base_det = cfg.get("detector", {"backend": "yolo"})
    detectors, sources = {}, {}
    for ccfg in cfg["cameras"]:
        dcfg = {**base_det, **ccfg.get("detector", {})}
        detectors[ccfg["name"]] = build_detector(dcfg)
        sources[ccfg["name"]] = open_source(ccfg["source"], ccfg["name"])
    replay = all(isinstance(s, FileStream) for s in sources.values())

    if serve:
        from .server import start_server
        s = cfg.get("server", {})
        start_server(pipe.state, s.get("host", "0.0.0.0"), s.get("port", 8080))

    fps = cfg.get("fps", 15)
    tol = cfg.get("sync_tolerance_s", 0.1)
    pool = ThreadPoolExecutor(max_workers=len(names))
    print(f"[drone3d] {'replaying files' if replay else 'live'}: {len(names)} cameras @ ~{fps} fps")
    next_tick = time.time()
    try:
        while True:
            frames, stamps = {}, []
            for n in names:
                f, ts = sources[n].read()
                if f is None:
                    if replay:
                        return
                    continue
                frames[n] = f
                stamps.append(ts)
            if len(frames) < 2:
                time.sleep(0.05)
                continue
            if not replay and max(stamps) - min(stamps) > tol:
                print(f"[drone3d] warning: camera frames {max(stamps) - min(stamps):.2f}s apart "
                      f"- use hardware/PTP sync for best accuracy")
            t = float(np.mean(stamps))
            futs = {n: pool.submit(detectors[n].detect, f) for n, f in frames.items()}
            dets = {n: fu.result() for n, fu in futs.items()}
            res = pipe.step(dets, t)
            if show:
                _show(pipe, frames, dets, res)
                if cv2.waitKey(1) & 0xFF == ord("q"):
                    return
            if not replay:
                next_tick += 1.0 / fps
                time.sleep(max(0.0, next_tick - time.time()))
    except KeyboardInterrupt:
        pass
    finally:
        for s in sources.values():
            s.close()


def _show(pipe, frames, dets, res):
    tiles = []
    for cam in pipe.cameras:
        f = frames.get(cam.name)
        if f is None:
            continue
        img = f.copy()
        for d in dets.get(cam.name, []):
            cv2.rectangle(img, (int(d.u - d.w / 2 - 4), int(d.v - d.h / 2 - 4)),
                          (int(d.u + d.w / 2 + 4), int(d.v + d.h / 2 + 4)), (0, 255, 255), 2)
        for tr in res.tracks:
            uv, front = cam.project([tr["enu"]])
            if front[0]:
                p = (int(uv[0, 0]), int(uv[0, 1]))
                cv2.circle(img, p, 14, (0, 255, 0), 2)
                cv2.putText(img, f"#{tr['id']} {tr['range_m']:.0f}m", (p[0] + 16, p[1]),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        cv2.putText(img, cam.name, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 255, 255), 2)
        tiles.append(cv2.resize(img, (640, 360)))
    cv2.imshow("drone3d", np.hstack(tiles))
