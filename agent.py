#!/usr/bin/env python3
"""Goal-driven agent: claude-haiku-5-5 decides every action through tools.

  ./run.sh agent "walk to the end of the hallway and come back"
  ./run.sh agent --avoid "..."      obstacle avoidance ON (default OFF)
  ./run.sh agent --viz "..."        live Rerun viewer + sensor recording + map (viz.py)
  ./run.sh agent --map "..."        lidar map + sensor recording without the viewer
  ./run.sh agent --speed 0.5 "..."  move speed (m/s; stick deflection with --avoid)

Manual tool-use loop. Tools:
  look(turn_first?)           optional turn, then camera frame (JPEG) + heading
  move(direction, seconds)    forward / left / right, any duration
  turn(degrees)               +right / -left, any magnitude, IMU closed-loop
  pose()                      x, y, heading, distance moved since the last pose()
  range_at(bearing, fov?)     lidar distance + walking clearance one way (ranging.py)
  ranges(step?)               360 deg lidar sweep (each call also logs the dog's own
                              range_obstacle next to ours, for comparison)
  nearest_obstacle()          bearing + distance of the closest lidar obstacle
  gap_width(bearing)          width of the opening that way, and whether the body fits
  objects()                   YOLO labels + bearing + lidar distance (vision.py); offered
                              only once the camera is calibrated (./run.sh camcal)
  trick(name)                 hello / dance / stretch / sit / stand
  finish(reason)              ends the run

Startup: API preflight (before he stands), obstacle avoidance set per --avoid
(never refuses to start over it), BalanceStand. Any API error is loud and
fatal: StopMove and exit. IMU/odometry silent > 3 s mid-run is fatal too.
At most MAX_STEPS model calls. ESC or Ctrl+C stops him at any point.
After every run: drift readout (path vs straight-line displacement, final
pose); with --map/--viz also runs/<ts>-agent.map/ (cloud.ply, grid.png, map.json).
Every step -> runs/<ts>-agent.jsonl. Backward isn't offered: he can't see
behind him. The lidar stream starts with --map/--viz, otherwise on the first
ranging tool call (it costs bandwidth on a link that drops sessions).
Tool bearings are degrees, POSITIVE = RIGHT like turn(); ranging.py's own
convention is positive = left, so tool() flips the sign.
"""
import argparse
import asyncio
import json
import math
import sys
import time
from datetime import datetime
from pathlib import Path

import anthropic

from feed import LiveFeed, Recorder
from llm import ApiFatal, describe, loud, make_client, preflight
from mapping import OBSTACLE_BAND_M, DriftTracker, VoxelMap, export_map
from nav import Nav, TelemetryLost, loud_telemetry
from ranging import BODY_LENGTH_M, CORRIDOR_M, Ranger, RangingUnavailable
from vision import CAMERA, FovNotMeasured, Vision
from robot import (
    ConnectFailed,
    QuitRequested,
    Robot,
    install_quit_handlers,
    read_keys,
    run_app,
)

# ─── Configuration ───────────────────────────────────────────────────
MODEL = "claude-haiku-5-5"
EFFORT = "low"
MAX_STEPS = 150            # model calls per run
KEEP_IMAGES = 3            # camera frames kept in history; older -> text placeholder
SPEED = 0.3                # move speed: m/s on sport Move; stick deflection with --avoid
SETTLE_S = 0.4             # pause before look() grabs a frame
REQUIRE_CAMERA = True      # refuse to run if no video frames after warm-up
LIDAR_WARMUP_S = 3.0       # first ranging call: wait this long for the first lidar window
# ─────────────────────────────────────────────────────────────────────

AVOID_ON_TEXT = """- Obstacle avoidance is active: the dog's own lidar stops it short of obstacles. If you command move("forward") and the dog does not actually move, something is blocking it (or the dog judged a gap too narrow): call look(), then turn and pick another direction to go around. Never keep pushing into a blocked direction."""
AVOID_OFF_TEXT = """- Obstacle avoidance is OFF. Nothing stops the dog except you: it will walk into whatever is in its path. Before each forward move, measure the way ahead with range_at(0) and keep the move inside walking_clearance_m: forward speed is {speed} m/s, so seconds <= walking_clearance_m / {speed}. Check the image too, for what the lidar misses."""

SYSTEM = """You control a Unitree Go2 robot dog through tools, in a real indoor space with people nearby. Pursue the user's goal one action at a time.

How the body works:
{avoid}
- Use pose() after moves to check progress. It reports how far the dog moved since the previous pose() call; a distance near zero after a move means it did not move.
- The camera faces forward only. The dog cannot see behind itself, so there is no backward move; turn first, then look, then move.
- turn(degrees): positive turns right (clockwise), negative turns left. Headings are degrees clockwise from where the dog faced at startup.
- move and turn take any duration or angle you choose. Short moves with a look() in between are a good default in unseen space; a longer move is fine across floor you have just seen to be clear.

Measuring distance - measure, don't estimate from the image:
- The lidar measures distances. ranges() is a 360-degree sweep, range_at(bearing) checks one direction (and returns walking_clearance_m), nearest_obstacle() finds the closest thing, gap_width(bearing) measures how wide an opening is. Measure before committing to a move, a turn toward a gap, or a doorway.
- Bearings work like turn(): degrees relative to where the dog faces now, positive = right, negative = left. To head toward something at bearing B, turn(B).
- Distances are from the dog's centre; its nose is {nose} m ahead of that. walking_clearance_m is how far the nose can go after turning to face that bearing. For a sidestep, the room you have is about obstacle_m - 0.2.
- A doorway is passable only if gap_width says fits (the body needs {corridor} m).
- Limits: the lidar sees about 3 m, and only things {band_lo}-{band_hi} m above the floor; it misses glass, very low objects, and overhangs. null means nothing seen in range, not proven clear - especially behind the dog, where the lidar does not look. Use the camera to tell what things are.
{objects}
Keep moving. Your default is to walk, not to stop:
- At startup you may be facing a wall or standing in a corner. Turning and walking to a better vantage point is expected and cheap - do it whenever your current view isn't useful.
- Not seeing the target from where you stand is never a reason to finish. Walk toward visible open floor, then look again from the new spot. Repeat as needed.
- If a move produces almost no distance in pose(), you are boxed in on that side - not done. look(), pick a different direction that shows open floor, turn to it, and go there.
- When in doubt between finishing and walking to open floor you can see, walk.

finish(reason) is only for:
1. The goal is achieved.
2. You are genuinely stuck after actually trying: you have looked and attempted several different open directions and none of them got you anywhere.
3. You are out of steps (each tool-result message tells you how many model turns remain).
Say which of these applies in the reason."""

TOOLS = [
    {"name": "look", "description": "Capture one image from the dog's forward camera. Returns the image and the current heading. Optionally rotate first with turn_first (degrees, positive = right, negative = left) - use this to scan in one step instead of calling turn() then look().",
     "input_schema": {"type": "object", "properties": {
         "turn_first": {"type": "number", "description": "Optional rotation before the photo, degrees"}}}},
    {"name": "move", "description": "Walk for a number of seconds, then stop. forward = straight ahead, left/right = sidestep.",
     "input_schema": {"type": "object", "properties": {
         "direction": {"type": "string", "enum": ["forward", "left", "right"]},
         "seconds": {"type": "number", "description": "How long to walk"}},
         "required": ["direction", "seconds"]}},
    {"name": "turn", "description": "Rotate in place. Positive degrees = right (clockwise), negative = left.",
     "input_schema": {"type": "object", "properties": {"degrees": {"type": "number"}},
                      "required": ["degrees"]}},
    {"name": "pose", "description": "Current position (x, y metres, odometry), heading, distance moved since the previous pose() call, and distance from the start.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "range_at", "description": "Lidar distance to the nearest obstacle in one direction, plus walking clearance (how far the nose can go after turning to face it). bearing_deg is relative to the current heading: 0 = straight ahead, positive = right, negative = left.",
     "input_schema": {"type": "object", "properties": {
         "bearing_deg": {"type": "number"},
         "fov_deg": {"type": "number", "description": "Width of the measured sector, default 10"}},
         "required": ["bearing_deg"]}},
    {"name": "ranges", "description": "Full 360-degree lidar sweep: distance to the nearest obstacle in each sector, keyed by bearing (0 = ahead, positive = right). null = nothing seen in lidar range.",
     "input_schema": {"type": "object", "properties": {
         "step_deg": {"type": "number", "description": "Sector width, default 15"}}}},
    {"name": "nearest_obstacle", "description": "Bearing (positive = right) and distance of the closest obstacle the lidar sees.",
     "input_schema": {"type": "object", "properties": {}}},
    {"name": "gap_width", "description": "Width of the opening (doorway, gap between objects) the dog would walk through heading toward bearing_deg (positive = right), and whether its body fits.",
     "input_schema": {"type": "object", "properties": {"bearing_deg": {"type": "number"}},
                      "required": ["bearing_deg"]}},
    {"name": "trick", "description": "Perform a built-in move: hello (wave), dance, stretch, sit, stand (stand back up after sit).",
     "input_schema": {"type": "object", "properties": {
         "name": {"type": "string", "enum": ["hello", "dance", "stretch", "sit", "stand"]}},
         "required": ["name"]}},
    {"name": "finish", "description": "End the run. Say whether the goal was achieved and why.",
     "input_schema": {"type": "object", "properties": {"reason": {"type": "string"}},
                      "required": ["reason"]}},
]
RANGE_TOOLS = ("range_at", "ranges", "nearest_obstacle", "gap_width")
# objects() is offered only once the camera is calibrated (./run.sh camcal -> vision.CAMERA).
OBJECTS_TOOL = {"name": "objects", "description": "What the camera sees right now and how far away: each recognised thing (person, chair, couch, dining table, potted plant, tv, ...) with its bearing (degrees, 0 = ahead, positive = right, like turn()), lidar distance in metres from the dog's centre, and detector confidence, nearest first. Cannot recognise doors or walls.",
                "input_schema": {"type": "object", "properties": {}}}
OBJECTS_TEXT = """- objects() tells you what the camera sees and how far away each thing is: label, bearing, lidar distance, confidence. Ask it instead of judging distances from the image; to go to something, turn(bearing) then move. It only knows everyday things (people, chairs, tables, couches, plants, screens, ...) - not doors, walls or openings: use gap_width() and ranges() for those. distance_source lidar = measured; camera = estimated from where the thing meets the floor (used when the lidar has nothing; less accurate, assumes a flat floor). distance_m null = no distance either way. Low confidence or an odd label (e.g. a chair seen from floor level called a bicycle) - check the image.
"""
TRICKS = {"hello": [("Hello", None)], "dance": [("Dance1", None)], "stretch": [("Stretch", None)],
          "sit": [("Sit", None)], "stand": [("RiseSit", None), ("BalanceStand", None)]}


def stamp():
    return datetime.now().isoformat(timespec="milliseconds")


def say(line):
    t = time.time()
    s = time.strftime("%H:%M:%S", time.localtime(t)) + f".{int(t % 1 * 1000):03d}"
    sys.stdout.write(f"\r\033[K{s}  {line}\n")
    sys.stdout.flush()


class Agent:
    def __init__(self, goal, avoid=False, viz=False, speed=SPEED, map_=False):
        self.goal = goal
        self.avoid = avoid
        self.speed = speed
        self.system = SYSTEM.format(avoid=AVOID_ON_TEXT if avoid else AVOID_OFF_TEXT.format(speed=speed),
                                    nose=BODY_LENGTH_M / 2, corridor=round(CORRIDOR_M, 2),
                                    band_lo=OBSTACLE_BAND_M[0], band_hi=OBSTACLE_BAND_M[1],
                                    objects=OBJECTS_TEXT if CAMERA is not None else "")
        self.tools = TOOLS + ([OBJECTS_TOOL] if CAMERA is not None else [])
        self.quit = asyncio.Event()
        self.robot = Robot(self.quit)
        self.nav = Nav(self.robot, self.quit)
        self.ranger = Ranger(self.nav)
        self.vision = Vision(self.robot, self.ranger)    # YOLO loads lazily / in run()
        self.client = make_client()
        self.start_pos = None
        self.last_pose_pos = None
        self.finished = None
        self.images = []          # (image block dict inside messages, heading) oldest first
        Path("runs").mkdir(exist_ok=True)
        self.log_path = Path("runs") / (datetime.now().strftime("%Y%m%d-%H%M%S") + "-agent.jsonl")
        self.viz = self.feed = None
        self.drift = DriftTracker()
        self.vmap = VoxelMap() if (map_ or viz) else None
        if viz:
            import viz as vizmod                  # rerun is only needed with --viz
            self.viz = vizmod.Viz(self.log_path.stem, vmap=self.vmap)
            say(f"VIZ  open {self.viz.url}")

    def on_stdin(self):
        if any(k in ("ESC", "CTRL_C", "EOF") for k in read_keys()):
            self.quit.set()

    def log(self, **row):
        with self.log_path.open("a") as f:
            f.write(json.dumps({"t": stamp(), **row}, default=str) + "\n")

    # ── tools ───────────────────────────────────────────────────────
    async def tool(self, name, args):
        """Execute one tool. Returns (content for tool_result, short summary)."""
        if name == "look":
            pre = ""
            if args.get("turn_first") not in (None, 0):
                deg = float(args["turn_first"])
                turned = await self.nav.turn_by(deg)
                pre = f"Turned {turned:.0f} deg first. "
            await self.nav.pause(SETTLE_S)
            jpeg = self.nav.jpeg_b64()
            heading = round(self.nav.heading())
            h = f"heading {heading} deg"
            if jpeg is None:
                return f"{pre}No camera frame available. {h}.", f"{pre}no frame, {h}"
            image = {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg}}
            self.images.append((image, heading))
            return [image, {"type": "text", "text": f"{pre}Forward camera view, {h}."}], f"{pre}frame, {h}"
        if name == "move":
            direction = args.get("direction")
            secs = max(float(args.get("seconds", 1)), 0.0)
            v = self.speed
            vec = {"forward": (v, 0), "left": (0, v), "right": (0, -v)}.get(direction)
            if vec is None:
                return f"Unknown direction {direction!r}; use forward, left or right.", "bad direction"
            end = time.monotonic() + secs
            while time.monotonic() < end:
                self.robot.drive(vec[0], vec[1], 0)
                await self.nav.pause(1.0 / self.robot.rate_hz())
            self.robot.drive(0, 0, 0)
            return f"Commanded {direction} for {secs:.1f} s. Call pose() to see how far you actually moved.", f"{direction} {secs:.1f}s"
        if name == "turn":
            deg = float(args.get("degrees", 0))
            turned = await self.nav.turn_by(deg)
            return (f"Turned {turned:.0f} deg (asked {deg:.0f}). Heading now {self.nav.heading():.0f} deg.",
                    f"{turned:+.0f} deg -> heading {self.nav.heading():.0f}")
        if name == "pose":
            p = self.nav.position()
            if p is None:
                return "Position unavailable (no odometry).", "no odometry"
            moved = math.hypot(p[0] - self.last_pose_pos[0], p[1] - self.last_pose_pos[1])
            from_start = math.hypot(p[0] - self.start_pos[0], p[1] - self.start_pos[1])
            self.last_pose_pos = p
            out = {"x_m": round(p[0], 2), "y_m": round(p[1], 2), "heading_deg": round(self.nav.heading()),
                   "moved_since_last_pose_m": round(moved, 2), "distance_from_start_m": round(from_start, 2)}
            return json.dumps(out), f"moved {moved:.2f} m, from start {from_start:.2f} m"
        if name == "objects":
            return await self.objects_tool()
        if name in RANGE_TOOLS:
            try:
                await self.ensure_lidar()
                return self.range_tool(name, args)
            except RangingUnavailable as e:
                return f"Lidar measurement unavailable: {e}. Use the camera instead.", f"unavailable: {e}"
        if name == "trick":
            steps = TRICKS.get(args.get("name"))
            if steps is None:
                return f"Unknown trick {args.get('name')!r}.", "bad trick"
            codes = []
            for cmd, param in steps:
                try:
                    codes.append(f"{cmd}={await self.robot.sport(cmd, param)}")
                except asyncio.TimeoutError:
                    codes.append(f"{cmd}=no-reply")
            return f"Robot reply codes (0 = accepted): {', '.join(codes)}", ", ".join(codes)
        if name == "finish":
            self.finished = str(args.get("reason", ""))
            return "Run ended.", self.finished
        return f"Unknown tool {name!r}.", "unknown tool"

    async def objects_tool(self):
        """YOLO on the current frame + lidar distance per box. Bearings flipped
        to positive = right. Also drawn in the viewer with --viz."""
        f, ft = self.robot.frame, self.robot.frame_t
        if f is None:
            return "No camera frame available.", "no frame"
        await self.ensure_lidar()
        try:
            objs, w = await asyncio.to_thread(self.vision.objects_now, f)
        except FovNotMeasured as e:
            return f"objects() unavailable: {e}", "fov not measured"
        except Exception as e:                    # model file missing, torch error: report, don't stop
            return f"Object detection failed: {type(e).__name__}: {e}. Use look() instead.", f"failed: {e}"
        if self.viz:
            from feed import frame_to_jpeg
            self.viz.objects(ft, objs, w, await asyncio.to_thread(frame_to_jpeg, f))
        out = [{"label": o["label"], "bearing_deg": -o["bearing_deg"], "distance_m": o["distance_m"],
                "distance_source": o.get("distance_source"), "confidence": o["confidence"]} for o in objs]
        self.log(event="objects", objects=objs, pose=self.nav.position(), heading_deg=round(self.nav.heading(), 1))
        summary = ", ".join(f"{o['label']} {o['distance_m']}m@{o['bearing_deg']:+.0f}" for o in out) or "nothing"
        return (json.dumps(out) if out else "Nothing recognised in the current camera view."), summary

    async def warm_detector(self):
        try:
            await asyncio.to_thread(self.vision.detector.warm)
            say("YOLO ready (yolov8n, offline)")
        except Exception as e:
            say(f"YOLO unavailable ({type(e).__name__}: {e}) - objects() and the overlay will report it")

    async def ensure_lidar(self):
        """Lidar on (first call only) and wait up to LIDAR_WARMUP_S for a window."""
        if not self.feed.lidar_on:
            self.feed.start_lidar()
            say("LIDAR on (first ranging call)")
            end = time.monotonic() + LIDAR_WARMUP_S
            while self.ranger.msgs == 0 and time.monotonic() < end:
                await self.nav.pause(0.1)

    def range_tool(self, name, args):
        """The ranging tools. Bearings in and out are positive = RIGHT (like
        turn()); ranging.py is positive = left, hence the minus signs."""
        snap = self.ranger.snapshot()
        if name == "range_at":
            b = float(args.get("bearing_deg", 0))
            fov = float(args.get("fov_deg", 10))
            r, c = snap.range_at(-b, fov), snap.clearance(-b)
            edge = round(snap.window_edge(-b), 2)
            out = {"bearing_deg": b, "obstacle_m": r, "walking_clearance_m": c}
            if r is None:
                out["note"] = f"nothing seen within lidar range that way (it reaches {edge} m)"
            elif c is None:
                out["walking_clearance_m"] = f">= {max(0.0, edge - BODY_LENGTH_M / 2):.2f} (edge of lidar range)"
            return json.dumps(out), f"{b:+.0f} deg: obstacle {r} m, clearance {out['walking_clearance_m']}"
        if name == "ranges":
            step = float(args.get("step_deg", 15))
            ours = {round(-k): v for k, v in snap.ranges(step).items()}
            ours = {k: ours[k] for k in sorted(ours)}
            self.log(event="ranges", step_deg=step, ours_right_positive=ours, dog=self.ranger.dog_ranges(),
                     pose=self.nav.position())
            near = snap.nearest_obstacle()
            out = {"ranges_m": {str(k): v for k, v in ours.items()},
                   "nearest": None if near is None else {"bearing_deg": -near[0], "distance_m": near[1]}}
            return json.dumps(out), f"{sum(v is not None for v in ours.values())}/{len(ours)} sectors hit, nearest {near}"
        if name == "nearest_obstacle":
            near = snap.nearest_obstacle()
            if near is None:
                return "No obstacle within lidar range.", "none"
            return (json.dumps({"bearing_deg": -near[0], "distance_m": near[1]}),
                    f"{-near[0]:+.0f} deg at {near[1]} m")
        b = float(args.get("bearing_deg", 0))              # gap_width
        g = snap.gap(-b)
        w = g["width_m"]
        out = {"bearing_deg": b, "width_m": w, "narrowest_at_m": g["at_m"], "body_needs_m": round(CORRIDOR_M, 2),
               "fits": None if w is None else w >= CORRIDOR_M, "blocked_at_m": g["blocked_at_m"]}
        if w is None:
            out["note"] = ("no opening with obstacles on both sides" +
                           (f"; the way is blocked at {g['blocked_at_m']} m" if g["blocked_at_m"] is not None else ""))
        return json.dumps(out), f"{b:+.0f} deg: width {w} m, fits {out['fits']}, blocked {g['blocked_at_m']}"

    def prune_images(self):
        """Keep only the last KEEP_IMAGES frames in history. Older image blocks
        are rewritten in place to a short text placeholder, so cost and latency
        stay flat instead of growing with every look(). Editing history like
        this invalidates later thinking blocks; the request sends
        prefix_mismatch_behavior="drop_block" so the API drops those blocks
        instead of returning a 400. Returns how many were pruned."""
        old, self.images = self.images[:-KEEP_IMAGES], self.images[-KEEP_IMAGES:]
        for block, heading in old:
            block.clear()
            block.update({"type": "text", "text": f"[earlier camera frame, heading {heading}]"})
        return len(old)

    # ── loop ────────────────────────────────────────────────────────
    async def loop(self):
        messages = [{"role": "user", "content": f"Goal: {self.goal}"}]
        for step in range(1, MAX_STEPS + 1):
            self.nav.check_telemetry()          # before every decision
            try:
                pruned = self.prune_images()
                response = await self.robot.until_quit(self.client.beta.messages.create(
                    model=MODEL, max_tokens=4096, output_config={"effort": EFFORT},
                    thinking={"type": "adaptive",
                              "block_binding": {"prefix_mismatch_behavior": "drop_block"}},
                    betas=["thinking-binding-controls-2026-08-01"],
                    system=self.system, tools=self.tools, messages=messages), timeout=None)
            except anthropic.APIError as e:
                raise ApiFatal(describe(e)) from e
            messages.append({"role": "assistant", "content": response.content})
            text = " ".join(b.text for b in response.content if b.type == "text").strip()
            calls = [b for b in response.content if b.type == "tool_use"]
            if text:
                say(f"#{step:<2} says: {text[:200]}")
            row = {"step": step, "t_response": stamp(), "stop_reason": response.stop_reason, "text": text,
                   "usage": {"in": response.usage.input_tokens, "out": response.usage.output_tokens},
                   "images_in_history": len(self.images), "pruned_now": pruned,
                   "thinking_dropped": sum(1 for x in (getattr(response, "input_transformations", None) or [])
                                           if getattr(x, "type", None) == "thinking_dropped"),
                   "calls": [], "pose": self.nav.position(), "heading_deg": round(self.nav.heading(), 1),
                   "yaw_rad": None if self.nav.yaw is None else round(self.nav.yaw, 4)}
            if self.viz:
                self.viz.decision(time.time(), step, text, [{"tool": c.name, "input": c.input} for c in calls],
                                  self.nav.heading())

            if response.stop_reason == "refusal":
                self.log(**row)
                raise ApiFatal(f"model refused (stop_details: {getattr(response, 'stop_details', None)})")
            if not calls:
                self.log(**row)
                say(f"#{step:<2} model stopped without finish() (stop_reason {response.stop_reason})")
                return f"model stopped: {response.stop_reason}"

            results = []
            for c in calls:
                content, summary = await self.tool(c.name, c.input)
                say(f"#{step:<2} {c.name}({json.dumps(c.input)[:80]}) -> {summary}")
                results.append({"type": "tool_result", "tool_use_id": c.id, "content": content})
                row["calls"].append({"tool": c.name, "input": c.input, "result": summary,
                                     "image": isinstance(content, list)})
            row["pose_after"] = self.nav.position()
            self.log(**row)
            if self.viz:
                for c in row["calls"]:
                    self.viz.event(time.time(), f"#{step} {c['tool']} -> {c['result']}", step=step)
            remaining = MAX_STEPS - step
            results.append({"type": "text", "text": f"Model turns remaining: {remaining}."
                            + (" This is your last one - call finish() with an honest reason." if remaining == 1 else "")})
            messages.append({"role": "user", "content": results})
            if self.finished is not None:
                return f"finish: {self.finished}"
        return f"step limit ({MAX_STEPS})"

    async def run(self):
        say(f"GOAL: {self.goal}")
        try:
            if CAMERA is not None or self.viz:   # load YOLO while connecting
                asyncio.ensure_future(self.warm_detector())
            say(f"API preflight ({MODEL}) ...")
            await self.robot.until_quit(preflight(self.client, MODEL), timeout=None)
            say("API OK")
            await self.robot.connect()
        except QuitRequested:
            print("Aborted before connecting.")
            return 1
        except ApiFatal as e:
            print(loud(str(e)))
            return 2
        except ConnectFailed as e:
            print(e)
            return 1
        try:
            say(await self.robot.apply_avoid(self.avoid))
            say(f"BalanceStand -> code {await self.robot.sport('BalanceStand')}")
            say(await self.nav.start(video=True) + f", log {self.log_path}")
            if REQUIRE_CAMERA and not self.nav.camera_ok():
                say("ABORT  camera is not delivering frames - refusing to run blind "
                    "(power-cycle the dog; set REQUIRE_CAMERA = False to override)")
                return 1
            if not self.nav.telemetry_ok():
                say("ABORT  IMU/odometry not streaming - refusing to run (reconnect or power-cycle the dog)")
                return 1
            self.start_pos = self.last_pose_pos = self.nav.position() or (0.0, 0.0)
            self.log(event="start", goal=self.goal, model=MODEL, start_pos=self.start_pos,
                     avoid=self.robot.avoid_on, path=self.robot.path_name(), speed=self.speed,
                     viz=bool(self.viz), map=self.vmap is not None)
            # Pose always (drift readout); lidar + recording with --map/--viz, else lidar
            # starts on the first ranging tool call (ensure_lidar).
            rec = Recorder(self.log_path.with_suffix(".sensors")) if self.vmap is not None else None
            self.feed = LiveFeed(self.robot, self.nav, viz=self.viz, recorder=rec,
                                 vmap=self.vmap, drift=self.drift, ranger=self.ranger,
                                 vision=self.vision if self.viz else None)
            self.feed.start(lidar=self.vmap is not None)    # else on the first ranging call
            if self.viz:
                self.viz.event(time.time(), f"START goal: {self.goal}  avoid {self.robot.avoid_on} "
                                            f"path {self.robot.path_name()} speed {self.speed}", step=0)
            print(">>> AGENT RUNNING - ESC or Ctrl+C to stop <<<")
            why = await self.loop()
            say(f"END: {why}")
            self.end(why)
        except QuitRequested:
            say("Stopped by ESC / Ctrl+C")
            self.end("ESC / Ctrl+C")
        except ApiFatal as e:
            print(loud(str(e)))
            self.end(f"API FAILURE: {e}")
            return 2
        except TelemetryLost as e:
            print(loud_telemetry(str(e)))
            self.end(f"TELEMETRY LOST: {e}")
            return 3
        except asyncio.TimeoutError as e:
            say(f"ABORT  robot did not answer: {e or 'request timed out'}")
            self.end(f"robot did not answer: {e}")
            return 1
        return 0

    def end(self, why):
        self.log(event="end", why=why)
        if self.viz:
            self.viz.event(time.time(), f"END {why}", level="WARN")


async def amain():
    p = argparse.ArgumentParser(add_help=False)
    p.add_argument("--mode")
    p.add_argument("--ip")        # consumed by robot.conn_target()
    p.add_argument("--avoid", action="store_true", help="obstacle avoidance ON (default OFF)")
    p.add_argument("--viz", action="store_true", help="live Rerun web viewer + sensor recording")
    p.add_argument("--map", action="store_true", help="lidar map + sensor recording without the viewer")
    p.add_argument("--speed", type=float, default=SPEED)
    p.add_argument("goal", nargs="*")
    args, _ = p.parse_known_args()
    goal = " ".join(args.goal).strip()
    if not goal:
        print('usage: ./run.sh agent [--avoid] [--viz] [--map] [--speed S] "your goal"'
              '   (e.g. "find the door and stop in front of it")')
        return 2
    try:
        a = Agent(goal, avoid=args.avoid, viz=args.viz, speed=args.speed, map_=args.map)
    except ApiFatal as e:
        print(loud(str(e)))
        return 2
    loop = asyncio.get_running_loop()
    install_quit_handlers(loop, a.quit)
    loop.add_reader(sys.stdin.fileno(), a.on_stdin)
    try:
        return await a.run()
    finally:
        if a.feed:
            await a.feed.stop()
        await a.robot.shutdown()          # StopMove first, then the readouts, viewer last
        if a.feed:
            print(a.drift.banner())
            map_line = None
            if a.vmap is not None:
                map_line = export_map(a.log_path.with_suffix(".map"), a.vmap, a.drift,
                                      source=str(a.log_path), extra={"goal": a.goal})
                print(map_line)
            a.log(event="summary", drift=a.drift.summary(), map=map_line)
        if a.viz:
            a.quit.clear()
            say(f"Run over; viewer still up at {a.viz.url}  - ESC / Ctrl+C to close it. "
                f"Replay later: ./run.sh viz {a.log_path}")
            await a.quit.wait()
        loop.remove_reader(sys.stdin.fileno())


if __name__ == "__main__":
    run_app(amain)
