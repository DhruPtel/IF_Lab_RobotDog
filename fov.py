#!/usr/bin/env python3
"""SUPERSEDED by ./run.sh camcal (checkerboard). Kept as a cross-check only.
On the dog (2026-12-03) turning-based FOV read ~71 deg: biased LOW, because
the camera is ~0.3 m ahead of the turning axis, so each turn also slides it
sideways and near objects shift ~20% extra (parallax); one FOV number also
can't describe this distorted lens. Do not paste its result into vision.py.

Measure the forward camera's horizontal field of view. MOVES THE DOG:
it stands, then turns in place only when you press a key.

  ./run.sh fov            then open the printed http://localhost:9090/... URL

The Rerun view shows the live frame with vertical gridlines every 10% of
the width. Put an object near the centre of the frame, then:

  a / d    turn ~20 deg left / right (lands ~10-15)   q / e    turn 30 deg (re-aim only)
  ESC / Ctrl+C   stop (StopMove), print the result

Two measurements per turn, printed as one line:
  - by eye: note how far an object near the centre moved, as a fraction s
    of the width (one gridline = 0.10). HFOV = 2 atan(tan(turn) / (2 s)).
    NOT turn / s: the lens is wide, and that linear rule reads ~30% high.
  - automatic: the IMU heading change (before vs after, settled) and ORB
    feature matches between the frames before and after. One focal length f
    is fitted to all matches in the central 70% of the frame: a pure
    rotation by `turn` moves a point at column x0 to
    c + f tan(atan((x0 - c) / f) - turn); f minimises the median residual
    (robust to bad matches), then is refined on the inliers (< 3 px).
    HFOV = 2 atan(W/2 / f).
    (Phase correlation was tried first: on the real dog's H.264 frames it
    locked onto the 16 px compression blocks - see git history.)
The lens is visibly barrel-distorted, so the pinhole HFOV fits the centre of
the frame best; bearings near the edges will be less accurate. Distant,
well-lit, textured scenery gives the most matches (the camera sits ahead of
the turning axis, so close objects add parallax). Each turn's before/after
frames go to runs/<ts>-fov/ for re-analysis.

Use a/d: bigger turns (q/e) average in off-centre content that moves
faster and bias the number up (~3 deg at 30 deg on the fake dog).
At the end it prints the median over the 3-20 deg settled turns (all turns
>= 3 deg if there are fewer than two) and the line to put in vision.py
(CAMERA_HFOV_DEG), and writes runs/<ts>-fov.json.
"""
import asyncio
import json
import math
import statistics
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np

from feed import frame_to_jpeg
from nav import Nav, TelemetryLost, loud_telemetry
from robot import (ConnectFailed, QuitRequested, Robot, avoid_requested, install_quit_handlers,
                   read_keys, run_app)

KEYS = {"a": -20, "d": 20, "q": -30, "e": 30}      # degrees asked, + = right (nav.turn_by).
# Small turns undershoot a lot on the dog (asked 10, got 2.7-4.9 on 2026-12-03), so a/d
# ask 20 to land ~10-15. Only the SETTLED IMU angle is used, never the asked one.
SETTLE_S = 1.0          # after a turn, before reading heading and frame
VIEW_HZ = 5
VIEW_WIDTH = 640
CENTRE_FRAC = 0.7       # use feature matches in this central fraction of the width
MIN_INLIERS = 15        # fewer -> the turn is reported but not used
INLIER_PX = 3.0
WEB_PORT, GRPC_PORT = 9090, 9876


def say(line):
    sys.stdout.write(f"\r\033[K{time.strftime('%H:%M:%S')}  {line}\n")
    sys.stdout.flush()


def gray(frame):
    return np.asarray(frame.to_image().convert("L"), dtype=np.uint8)


def match_points(a, b):
    """ORB matches between two grayscale frames: (x0, y0), (x1, y1) arrays."""
    import cv2
    orb = cv2.ORB_create(nfeatures=3000)
    ka, da = orb.detectAndCompute(a, None)
    kb, db = orb.detectAndCompute(b, None)
    if da is None or db is None:
        return np.empty((0, 2)), np.empty((0, 2))
    ms = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True).match(da, db)
    p0 = np.array([ka[m.queryIdx].pt for m in ms]).reshape(-1, 2)
    p1 = np.array([kb[m.trainIdx].pt for m in ms]).reshape(-1, 2)
    return p0, p1


def fit_focal(p0, p1, width, height, turned_deg):
    """One pinhole focal length (px) from matches across a pure yaw of
    turned_deg (+ = right). Returns dict or None if too few inliers."""
    c = width / 2
    keep = ((np.abs(p0[:, 0] - c) < CENTRE_FRAC * width / 2) & (np.abs(p1[:, 0] - c) < CENTRE_FRAC * width / 2)
            & (np.abs(p1[:, 1] - p0[:, 1]) < 0.05 * height))          # yaw moves points sideways only
    u0, x1 = p0[keep, 0] - c, p1[keep, 0]
    if len(u0) < MIN_INLIERS:
        return {"matches": int(len(u0)), "inliers": 0}
    th = math.radians(turned_deg)
    hfovs = np.arange(40.0, 175.0, 0.1)
    fs = (width / 2) / np.tan(np.radians(hfovs) / 2)                  # candidate focal lengths
    pred = c + fs[:, None] * np.tan(np.arctan(u0[None, :] / fs[:, None]) - th)
    res = np.abs(pred - x1[None, :])
    i = int(np.argmin(np.median(res, axis=1)))                        # least median: ignores bad matches
    inl = res[i] < INLIER_PX
    if inl.sum() < MIN_INLIERS:
        return {"matches": int(len(u0)), "inliers": int(inl.sum())}
    j = int(np.argmin((np.minimum(res[:, inl], 10.0) ** 2).mean(axis=1)))   # refine on the inliers
    return {"matches": int(len(u0)), "inliers": int(inl.sum()), "focal_px": round(float(fs[j]), 1),
            "hfov_pinhole_deg": round(float(hfovs[j]), 1),
            "median_residual_px": round(float(np.median(res[j][inl])), 2),
            "shift_px": round(float(np.median(x1[inl] - (u0[inl] + c))), 1)}


class Fov:
    def __init__(self):
        self.quit = asyncio.Event()
        self.robot = Robot(self.quit)
        self.nav = Nav(self.robot, self.quit)
        self.keys = asyncio.Queue()
        self.rows = []
        self.log_path = Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-fov.json")
        self.frames = self.log_path.with_suffix("")
        self.frames.mkdir(parents=True, exist_ok=True)

    def on_stdin(self):
        for k in read_keys():
            if k in ("ESC", "CTRL_C", "EOF"):
                self.quit.set()
            elif k in KEYS:
                self.keys.put_nowait(k)

    def viewer(self):
        import rerun as rr
        import rerun.blueprint as rrb
        rr.init("robodog-fov")
        bp = rrb.Blueprint(rrb.Spatial2DView(origin="camera", name="camera + 10% gridlines"))
        url = rr.serve_grpc(grpc_port=GRPC_PORT, default_blueprint=bp)
        rr.serve_web_viewer(web_port=WEB_PORT, open_browser=False, connect_to=url)
        return rr, f"http://localhost:{WEB_PORT}/?url={url}"

    async def stream(self, rr):
        """Frame -> Rerun at VIEW_HZ, gridlines drawn once the size is known."""
        drawn = None
        while True:
            await asyncio.sleep(1.0 / VIEW_HZ)
            f = self.robot.frame
            if f is None:
                continue
            jpeg = await asyncio.to_thread(frame_to_jpeg, f, VIEW_WIDTH)
            h = round(f.height * VIEW_WIDTH / f.width)
            if drawn != h:
                xs = [VIEW_WIDTH * i / 10 for i in range(1, 10)]
                rr.log("camera/grid", rr.LineStrips2D([[(x, 0), (x, h)] for x in xs],
                                                      labels=[f"{i * 10}%" for i in range(1, 10)],
                                                      colors=[(255, 230, 0)], radii=[0.6]), static=True)
                drawn = h
            rr.set_time("time", timestamp=time.time())
            rr.log("camera", rr.EncodedImage(contents=jpeg, media_type="image/jpeg"))

    async def measure(self, deg):
        await self.nav.pause(SETTLE_S)
        h0, f0 = self.nav.heading(), self.robot.frame
        await self.nav.turn_by(deg)
        await self.nav.pause(SETTLE_S)
        h1, f1 = self.nav.heading(), self.robot.frame
        turned = (h1 - h0 + 180) % 360 - 180               # + = right, IMU, settled
        a, b = gray(f0), gray(f1)
        h, w = a.shape
        n = len(self.rows) + 1
        f0.to_image().save(self.frames / f"turn{n:02d}-before.jpg", quality=92)
        f1.to_image().save(self.frames / f"turn{n:02d}-after.jpg", quality=92)
        fit = {"matches": 0, "inliers": 0}
        if abs(turned) >= 1:
            p0, p1 = await asyncio.to_thread(match_points, a, b)
            fit = await asyncio.to_thread(fit_focal, p0, p1, w, h, turned)
        row = {"turn": n, "asked_deg": deg, "turned_deg": round(turned, 2), "frame_width": w, **fit}
        self.rows.append(row)
        if "hfov_pinhole_deg" in row:
            say(f"turned {turned:+6.1f} deg (asked {deg:+d})  {row['inliers']}/{row['matches']} matches agree, "
                f"shift {row['shift_px']:+.0f} px  ->  HFOV {row['hfov_pinhole_deg']} deg")
        else:
            say(f"turned {turned:+6.1f} deg (asked {deg:+d})  only {row['inliers']}/{row['matches']} matches agree "
                f"- not used. Aim at something brighter / more textured")

    def result(self):
        good = [r for r in self.rows if abs(r["turned_deg"]) >= 3 and "hfov_pinhole_deg" in r]
        small = [r for r in good if abs(r["turned_deg"]) <= 20]
        good = small if len(small) >= 2 else good
        out = {"rows": self.rows, "turns_used": len(good)}
        if good:
            out["hfov_pinhole_deg_median"] = round(statistics.median(r["hfov_pinhole_deg"] for r in good), 1)
            out["spread_deg"] = round(max(r["hfov_pinhole_deg"] for r in good)
                                      - min(r["hfov_pinhole_deg"] for r in good), 1)
        Path("runs").mkdir(exist_ok=True)
        self.log_path.write_text(json.dumps(out, indent=2))
        print(f"\nFOV result -> {self.log_path}")
        if not good:
            print(f"  no usable turns (need >= 3 deg and >= {MIN_INLIERS} agreeing feature matches)")
            return
        print(f"  {len(good)} turns, HFOV median {out['hfov_pinhole_deg_median']} deg (spread {out['spread_deg']})")
        print("  cross-check only (biased low by parallax in a room) - the lens model comes from "
              "./run.sh camcal")

    async def run(self):
        rr, url = self.viewer()
        say(f"VIEWER  open {url}")
        try:
            await self.robot.connect()
        except QuitRequested:
            return 1
        except ConnectFailed as e:
            print(e)
            return 1
        streamer = None
        try:
            say(await self.robot.apply_avoid(avoid_requested()))
            say(f"BalanceStand -> code {await self.robot.sport('BalanceStand')}")
            say(await self.nav.start(video=True))
            if not self.nav.camera_ok() or not self.nav.telemetry_ok():
                say("ABORT  need camera frames and IMU/odometry")
                return 1
            streamer = asyncio.ensure_future(self.stream(rr))
            say("READY  a/d = turn ~20 deg left/right, q/e = 30 deg (re-aim), ESC = stop")
            while True:
                get = asyncio.ensure_future(self.keys.get())
                done, _ = await asyncio.wait({get, asyncio.ensure_future(self.quit.wait())},
                                             return_when=asyncio.FIRST_COMPLETED)
                if self.quit.is_set():
                    get.cancel()
                    raise QuitRequested()
                await self.measure(KEYS[get.result()])
        except QuitRequested:
            say("Stopped by ESC / Ctrl+C")
        except TelemetryLost as e:
            print(loud_telemetry(str(e)))
            return 3
        except asyncio.TimeoutError as e:
            say(f"ABORT  robot did not answer: {e or 'request timed out'}")
            return 1
        finally:
            if streamer:
                streamer.cancel()
        return 0


async def amain():
    f = Fov()
    loop = asyncio.get_running_loop()
    install_quit_handlers(loop, f.quit)
    loop.add_reader(sys.stdin.fileno(), f.on_stdin)
    try:
        return await f.run()
    finally:
        loop.remove_reader(sys.stdin.fileno())
        await f.robot.shutdown()
        f.result()


if __name__ == "__main__":
    run_app(amain)
