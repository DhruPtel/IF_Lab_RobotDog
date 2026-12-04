#!/usr/bin/env python3
"""Camera-only distance experiment: how far is the object, from the camera alone?
The dog stands (BalanceStand) and does NOT walk.

  ./run.sh camdist --height 0.XX        camera lens height above the floor, metres

Needs the camera calibration (./run.sh camcal first). The camera height is
taped once, with him standing: floor to the centre of the front camera lens.

Method (vision.ground_distance): on a flat floor, the row where an object's
bottom edge meets the floor fixes its distance, given the camera height and
its downward tilt. The tilt isn't known, so this experiment fits it from the
taped trials and reports the error honestly (leave-one-out).

Use a PERSON standing (feet on the floor) or a CHAIR - things YOLO knows. A
cardboard box is not a COCO class. Per trial:
  1. place the target straight ahead (or off to the side: bearing is logged)
     and tape the floor distance from the dog's BODY CENTRE (~35 cm behind
     his nose) to the nearest point where the target touches the floor
  2. SPACE: captures a frame, detects, picks the detection nearest the frame
     centre, saves the annotated frame
  3. type the taped distance in cm + Enter (Enter alone discards the trial)
Good spread: 0.6, 0.8, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0 m. ESC = finish.

At the end: fitted tilt, then per trial true / camera estimate / error with
the tilt fitted on the OTHER trials, the lidar distance if the lidar is up,
and the lines to paste into vision.py. Log + frames: runs/<ts>-camdist/.
"""
import argparse
import asyncio
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import vision
from nav import Nav, TelemetryLost, loud_telemetry
from ranging import Ranger, RangingUnavailable
from robot import (ConnectFailed, QuitRequested, Robot, ask_number, avoid_requested,
                   install_quit_handlers, read_keys, run_app)

LIDAR_WAIT_S = 3.0


def say(line):
    sys.stdout.write(f"\r\033[K{time.strftime('%H:%M:%S')}  {line}\n")
    sys.stdout.flush()


def loo(rows, w, h, camera, cam_h):
    """Leave-one-out: each trial's estimate with the tilt fitted on the others."""
    out = []
    for i, r in enumerate(rows):
        rest = [(o["x"], o["y_bottom"], o["true_m"]) for j, o in enumerate(rows) if j != i]
        if len(rest) < 1:
            out.append(None)
            continue
        t, _ = vision.fit_tilt(rest, w, h, camera, cam_h)
        g = vision.ground_distance(r["x"], r["y_bottom"], w, h, camera, cam_h, t)
        out.append(None if g is None else g["distance_m"])
    return out


class CamDist:
    def __init__(self, cam_h):
        self.cam_h = cam_h
        self.quit = asyncio.Event()
        self.robot = Robot(self.quit)
        self.nav = Nav(self.robot, self.quit)
        self.ranger = Ranger(self.nav)
        self.detector = vision.Detector()
        self.keys = asyncio.Queue()
        self.rows = []
        self.dir = Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-camdist")
        self.dir.mkdir(parents=True, exist_ok=True)
        self.size = None

    def on_stdin(self):
        for k in read_keys():
            if k in ("ESC", "CTRL_C", "EOF"):
                self.quit.set()
            else:
                self.keys.put_nowait(k)

    def log(self, **row):
        with (self.dir / "log.jsonl").open("a") as f:
            f.write(json.dumps({"t": datetime.now().isoformat(timespec="milliseconds"), **row}) + "\n")

    async def wait_space(self):
        while True:
            get = asyncio.ensure_future(self.keys.get())
            stop = asyncio.ensure_future(self.quit.wait())
            await asyncio.wait({get, stop}, return_when=asyncio.FIRST_COMPLETED)
            stop.cancel()
            if self.quit.is_set():
                get.cancel()
                raise QuitRequested()
            if get.result() == " ":
                return

    def capture(self, frame):
        """Blocking: detect, pick the detection nearest the centre, annotate."""
        from PIL import ImageDraw
        img = vision.frame_image(frame)
        dets = self.detector.detect(img)
        if not dets:
            return img, None, []
        cx = img.width / 2
        pick = min(dets, key=lambda d: abs((d[2][0] + d[2][2]) / 2 - cx))
        dr = ImageDraw.Draw(img)
        for d in dets:
            dr.rectangle(d[2], outline=(60, 230, 90) if d is pick else (150, 150, 150), width=2)
            dr.text((d[2][0] + 3, d[2][1] + 3), f"{d[0]} {d[1]:.2f}", fill=(60, 230, 90))
        return img, pick, dets

    async def trial(self, n):
        say(f"[{n}] place the target, tape it, SPACE = capture")
        await self.wait_space()
        frame = self.robot.frame
        if frame is None:
            say("    no camera frame")
            return
        img, pick, dets = await asyncio.to_thread(self.capture, frame)
        self.size = (img.width, img.height)
        if pick is None:
            say("    nothing detected - use a person or a chair, closer to the centre")
            return
        label, conf, (x0, y0, x1, y1) = pick
        x, yb = (x0 + x1) / 2, y1
        clipped = y1 >= img.height - 2
        lidar = None
        try:
            snap = self.ranger.snapshot()
            hit = snap.hit(vision.CAMERA.bearing(x, (y0 + y1) / 2, img.width, img.height), 4,
                           origin_a=vision.CAMERA_FORWARD_M)
            lidar = None if hit is None else hit["distance_m"]
        except RangingUnavailable:
            pass
        est = ""
        if len(self.rows) >= 2:
            t, _ = vision.fit_tilt([(r["x"], r["y_bottom"], r["true_m"]) for r in self.rows],
                                   img.width, img.height, vision.CAMERA, self.cam_h)
            g = vision.ground_distance(x, yb, img.width, img.height, vision.CAMERA, self.cam_h, t)
            est = f"  camera estimate {g['distance_m']:.2f} m (tilt so far {t} deg)" if g else ""
        say(f"    {label} {conf:.2f}  bottom edge row {yb:.0f}/{img.height}"
            + ("  !! bottom edge at the frame edge - too close, move it further" if clipped else "")
            + (f"  lidar {lidar} m" if lidar is not None else "  lidar -") + est
            + (f"  ({len(dets)} detections)" if len(dets) > 1 else ""))
        true_cm = await ask_number("    taped distance from body centre, cm (Enter = discard): ", self.keys, self.quit)
        if true_cm is None or clipped:
            say("    discarded")
            return
        name = f"{len(self.rows) + 1:02d}-{true_cm:.0f}cm.jpg"
        img.save(self.dir / name)
        row = {"trial": len(self.rows) + 1, "label": label, "confidence": round(conf, 2),
               "box": [round(v, 1) for v in (x0, y0, x1, y1)], "x": round(x, 1), "y_bottom": round(yb, 1),
               "width": img.width, "height": img.height, "true_m": round(true_cm / 100, 3),
               "lidar_m": lidar, "pitch_rad": self.nav.pitch, "frame": name}
        self.rows.append(row)
        self.log(**row)

    def report(self):
        if not self.rows or self.size is None:
            print("\nNo trials.")
            return
        w, h = self.size
        cam = vision.CAMERA
        pts = [(r["x"], r["y_bottom"], r["true_m"]) for r in self.rows]
        tilt, rms = vision.fit_tilt(pts, w, h, cam, self.cam_h)
        held = loo(self.rows, w, h, cam, self.cam_h)
        print(f"\nfitted tilt {tilt} deg (rms {rms:.3f} m over {len(pts)} trials), camera height {self.cam_h} m, "
              f"lens: {cam.source}")
        pitches = [r["pitch_rad"] for r in self.rows if r["pitch_rad"] is not None]
        if pitches:
            print(f"IMU pitch over the trials: {math.degrees(min(pitches)):+.2f} .. {math.degrees(max(pitches)):+.2f} deg"
                  " (a spread > ~1 deg means body pitch matters and should go into the model)")
        print(f"\n{'#':>2} {'label':<8} {'true m':>7} {'camera m':>9} {'err m':>7} {'err %':>6}   {'lidar m':>7}")
        for r, est in zip(self.rows, held):
            err = None if est is None else est - r["true_m"]
            print(f"{r['trial']:>2} {r['label']:<8} {r['true_m']:>7.2f} "
                  f"{'-' if est is None else f'{est:.2f}':>9} {'-' if err is None else f'{err:+.2f}':>7} "
                  f"{'-' if err is None else f'{100 * err / r['true_m']:+.0f}':>6}   "
                  f"{'-' if r['lidar_m'] is None else r['lidar_m']:>7}")
        print("(camera m = leave-one-out: tilt fitted on the other trials)")
        print(f"\nvision.py:  CAMERA_HEIGHT_M = {self.cam_h}   # taped, floor to lens centre, standing")
        print(f"            CAMERA_TILT_DEG = {tilt}   # ./run.sh camdist {datetime.now():%Y-%m-%d}: fitted "
              f"over {len(pts)} taped trials, rms {rms:.3f} m")
        self.log(event="summary", tilt_deg=tilt, rms_m=round(rms, 3), camera_height_m=self.cam_h,
                 lens=cam.source, loo_estimates=held)
        print(f"log + frames: {self.dir}/")

    async def run(self):
        say("loading YOLO ...")
        await asyncio.to_thread(self.detector.warm)
        try:
            await self.robot.connect()
        except QuitRequested:
            return 1
        except ConnectFailed as e:
            print(e)
            return 1
        try:
            say(await self.robot.apply_avoid(avoid_requested()))
            say(f"BalanceStand -> code {await self.robot.sport('BalanceStand')}  (he stands; nothing else moves)")
            say(await self.nav.start(video=True))
            if not self.nav.camera_ok():
                say("ABORT  no camera frames")
                return 1
            self.robot.start_lidar(lambda pts, meta: self.ranger.on_lidar(pts, meta.get("resolution") or 0.05))
            end = time.monotonic() + LIDAR_WAIT_S
            while self.ranger.msgs == 0 and time.monotonic() < end:
                await self.nav.pause(0.1)
            say(f"lidar: {'streaming - its distance is logged alongside' if self.ranger.msgs else 'NOT streaming - camera only'}")
            n = 1
            while True:
                await self.trial(n)
                n += 1
        except QuitRequested:
            say("Finished")
        except TelemetryLost as e:
            print(loud_telemetry(str(e)))
            return 3
        except asyncio.TimeoutError as e:
            say(f"ABORT  robot did not answer: {e or 'request timed out'}")
            return 1
        return 0


async def amain():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--height", type=float, default=vision.CAMERA_HEIGHT_M,
                   help="camera lens height above the floor, metres (taped)")
    args, _ = p.parse_known_args()
    if vision.CAMERA is None:
        print("camera not calibrated: run ./run.sh camcal first (checkerboard)")
        return 2
    if args.height is None:
        print("camera height unknown: tape floor -> centre of the front camera lens (dog standing), "
              "then ./run.sh camdist --height 0.XX")
        return 2
    c = CamDist(args.height)
    loop = asyncio.get_running_loop()
    install_quit_handlers(loop, c.quit)
    loop.add_reader(sys.stdin.fileno(), c.on_stdin)
    try:
        return await c.run()
    finally:
        loop.remove_reader(sys.stdin.fileno())
        await c.robot.shutdown()
        c.report()


if __name__ == "__main__":
    run_app(amain)
