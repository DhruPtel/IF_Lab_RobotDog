"""pass_gap: walk through a tight opening (doorway, gap between furniture)
in one closed-loop manoeuvre instead of turn / move / look round trips
through the model.

  1. Measure: ranging gap() along the asked bearing finds the two cells that
     set the width (the jambs). Opening centre C = their midpoint; passing
     direction n = perpendicular to the jamb line, pointing away from the dog.
     Refuses (moves nothing) if it's too narrow, too skewed, too far, or he
     is already too close to line up.
  2. Square up: turn to face n (nav.turn_by, closed loop on the IMU).
  3. Line up and go through, ~10 Hz, on lidar odometry (the same frame as the
     lidar cells):
       lateral offset e from the centre line -> sidestep (y) back onto it
       heading error vs n                     -> yaw
       forward creep only once lined up (|e| <= ENTRY_TOL_M, heading within
       ENTRY_HDG_DEG) while the nose is still short of the opening; once in,
       keep going and keep correcting.
     The jamb estimates are refreshed from every new lidar window while they
     are still ahead of him (the lidar faces forward; beside and behind him
     is memory).
  4. Stop when the whole body is ENTRY_EXIT_M past the jamb line, or on any of:
     a cell within CONTACT_M of his side, something in front of the nose within
     FRONT_STOP_M, no forward progress for STALL_S, lidar older than
     LIDAR_MAX_AGE_S, no lidar pose, TIMEOUT_S.

Every number below is a first guess, tuned only on the simulated dog
(`python gap_pass.py`). On the real dog, watch the trace in the log.

Bearings in: positive = RIGHT (like agent turn()). Internally odom frame,
yaw CCW, "left" = +t.
"""
import math
import time

import numpy as np

from mapping import quat_yaw
from nav import wrap180
from ranging import BODY_LENGTH_M, BODY_WIDTH_M, RangingUnavailable

# ─── Configuration ───────────────────────────────────────────────────
PASS_SPEED = 0.3         # forward (m/s, sport Move). 12-04 on the dog: 0.1-0.15 commands make him
                         # step in place without moving; 0.3 walks
MIN_SIDE_M = 0.05        # refuse unless the opening leaves this much per side (after -1 cell). With the
                         # 0.36 m leg width the narrowest gap stays ~0.46 m, as before.
                         # 12-04: at 0.03 the agent sent him into a 0.38 m gap between objects
MAX_SKEW_DEG = 45        # refuse if the opening's normal is this far off the asked bearing
MAX_APPROACH_M = 2.5     # refuse if his centre is further than this from the opening
ENTRY_TOL_M = 0.05       # lateral offset allowed before the nose enters
ENTRY_HDG_DEG = 4.0      # heading error allowed before the nose enters
ENTRY_ZONE_M = 0.10      # "entering" = nose within this of the jamb line
EXIT_M = 0.30            # done when the tail is this far past the jamb line and nothing flanks him
                         # (was 0.10: his next turn swung the back legs into the frame)
MAX_DEPTH_M = 1.0        # ... or this much further (a passage, not a doorway)
K_LAT = 1.5              # sidestep m/s per m of offset
LAT_DEAD_M = 0.03        # no sidestep below this offset (gait sway; LAT_MIN would overshoot)
LAT_MIN, LAT_MAX = 0.3, 0.3    # 12-04: 0.10 moved 3.6 cm then stalled; 0.2 left him stuck 0.11 m off; 0.3 sidesteps
K_YAW = 1.2              # yaw rad/s per rad of heading error
YAW_DEAD_DEG = 1.0
Z_MIN, Z_MAX = 0.25, 0.4    # nav.turn_to learned ~0.25 as his minimum yaw command
ALIGN_TURN_DEG = 3.0     # turn in place first if the heading is further off than this
REFIND_R_M = 0.12        # a new jamb cell must lie this close to the previous estimate
REFIND_TIE_M = 0.025     # cells this close to the innermost count as tied (half a voxel)
JAMB_ALPHA = 0.4         # low-pass on jamb updates
CONTACT_M = 0.01         # stop if a cell centre beside the body is closer than this to his side
SELF_IGNORE_M = 0.0      # cells inside the body outline = his own legs/noise, ignored
                         # (12-04: a cell 0.058 m inside his outline stopped him at the door)
FRONT_STOP_M = 0.10      # stop if something is this close in front of the nose, in his width
STALL_S = 2.5            # forward commanded this long with < STALL_PROGRESS_M progress -> stop
STALL_PROGRESS_M = 0.04
LIDAR_MAX_AGE_S = 1.0
TIMEOUT_S = 45.0
# ─────────────────────────────────────────────────────────────────────


def _clamp_mag(err, k, dead, lo, hi):
    """Proportional command with a dead band and a minimum (the dog ignores
    tiny commands) and maximum magnitude. Same sign as err."""
    if abs(err) < dead:
        return 0.0
    return math.copysign(min(max(k * abs(err), lo), hi), err)


class GapPass:
    def __init__(self, nav, ranger, robot, viz=None, confirm=None):
        self.nav, self.ranger, self.robot, self.viz = nav, ranger, robot, viz
        self.confirm = confirm                # camcheck.CameraConfirm: camera vetoes FRONT stops only
        self._last = None                     # (cells X, Y, pose, yaw) for the stop display

    def _pose(self):
        if not (self.nav.pose_ok() and self.nav.pose_q is not None):
            raise RangingUnavailable("no lidar odometry pose (rt/utlidar/robot_pose)")
        (x, y, _), q = self.nav.pose3()
        return np.array([x, y]), quat_yaw(q)

    # ── geometry ────────────────────────────────────────────────────
    def measure(self, bearing_right_deg):
        """Find the opening. Returns (geometry dict, None) or (None, reason)."""
        snap = self.ranger.snapshot()
        g = snap.gap(-bearing_right_deg)
        if g["width_m"] is None:
            why = "no opening with obstacles on both sides that way"
            if g["blocked_at_m"] is not None:
                why += f"; blocked at {g['blocked_at_m']} m"
            return None, why
        L = np.array(snap.to_odom(*g["left_ab"]))
        R = np.array(snap.to_odom(*g["right_ab"]))
        geo = self._frame(L, R, snap.yaw + math.radians(-bearing_right_deg))
        geo["res"] = snap.res
        return geo, None

    @staticmethod
    def _frame(L, R, toward_yaw):
        """Centre, passing direction n (perpendicular to the jamb line, the
        side facing toward_yaw) and t (left of n)."""
        d = L - R
        w = float(np.hypot(*d))
        n = np.array([d[1], -d[0]]) / w
        if n @ np.array([math.cos(toward_yaw), math.sin(toward_yaw)]) < 0:
            n = -n
        return {"L": L, "R": R, "C": (L + R) / 2, "n": n, "t": np.array([-n[1], n[0]]), "width_raw": w}

    def _refine(self, geo, X, Y, P, psi):
        """Move each jamb estimate toward the innermost cell near it, while
        that jamb is still in front of him (lidar faces forward)."""
        c, s = math.cos(psi), math.sin(psi)
        for key, inner in (("L", np.argmin), ("R", np.argmax)):
            J = geo[key]
            if (J - P) @ np.array([c, s]) < 0.1:               # beside or behind him: memory only
                continue
            near = np.hypot(X - J[0], Y - J[1]) <= REFIND_R_M
            if not near.any():
                continue
            lat = (X[near] - geo["C"][0]) * geo["t"][0] + (Y[near] - geo["C"][1]) * geo["t"][1]
            side = lat > 0 if key == "L" else lat < 0
            if not side.any():
                continue
            cand = np.flatnonzero(near)[side]
            lat = lat[side]
            best = lat[inner(lat)]
            cand = cand[np.abs(lat - best) <= REFIND_TIE_M]      # innermost, and of those
            along = (X[cand] - geo["C"][0]) * geo["n"][0] + (Y[cand] - geo["C"][1]) * geo["n"][1]
            idx = cand[np.argmin(along)]                          # the entry face (nearest him)
            geo[key] = (1 - JAMB_ALPHA) * J + JAMB_ALPHA * np.array([X[idx], Y[idx]])
        new = self._frame(geo["L"], geo["R"], math.atan2(geo["n"][1], geo["n"][0]))
        geo.update(new)

    @staticmethod
    def _clearances(X, Y, P, psi):
        """(left, right, front) clearances in metres from his outline to the
        nearest cell centre, from the current pose (None = nothing there)."""
        c, s = math.cos(psi), math.sin(psi)
        dx, dy = X - P[0], Y - P[1]
        a, b = dx * c + dy * s, -dx * s + dy * c
        side = np.abs(b) - BODY_WIDTH_M / 2
        beside = (np.abs(a) <= BODY_LENGTH_M / 2 + 0.05) & (side > -SELF_IGNORE_M)
        lm, rm = beside & (b > 0), beside & (b < 0)
        front = (a > BODY_LENGTH_M / 2 - 0.02) & (np.abs(b) <= BODY_WIDTH_M / 2)
        f = lambda m, v: float(v[m].min()) if m.any() else None  # noqa: E731
        return f(lm, side), f(rm, side), f(front, a - BODY_LENGTH_M / 2)

    # ── the manoeuvre ───────────────────────────────────────────────
    async def run(self, bearing_right_deg, speed=PASS_SPEED, progress=None, dry_run=False, jambs=None):
        """dry_run: measure and run every refusal check, then return result
        'measured' without moving. Returns a dict: result 'through' | 'refused' | 'stopped', reason,
        and numbers for the log (trace = sampled control state)."""
        say = progress or (lambda m: None)
        t0 = time.monotonic()
        if jambs is not None:                 # the caller already found this door (odom L, R): use it,
            P, psi = self._pose()             # don't re-measure along a ray and pick other edges
            geo = self._frame(np.array(jambs[0]), np.array(jambs[1]), psi + math.radians(-bearing_right_deg))
            geo["res"] = self.ranger.res or 0.05
        else:
            geo, why = self.measure(bearing_right_deg)
            if geo is None:
                return {"result": "refused", "reason": why}
        P, psi = self._pose()
        res = geo["res"]
        w_eff = geo["width_raw"] - res
        need = BODY_WIDTH_M + 2 * MIN_SIDE_M
        s0, e0 = float((P - geo["C"]) @ geo["n"]), float((P - geo["C"]) @ geo["t"])
        skew = abs(wrap180(math.degrees(math.atan2(geo["n"][1], geo["n"][0]) - psi) + bearing_right_deg))
        out = {"width_m": round(w_eff, 3), "body_needs_m": round(need, 3),
               "start_offset_m": round(e0, 3), "start_distance_m": round(-s0, 3), "skew_deg": round(skew, 1)}
        if w_eff < need:
            return {**out, "result": "refused",
                    "reason": f"too narrow: {w_eff:.2f} m usable, the body needs {need:.2f} m"}
        if skew > MAX_SKEW_DEG:
            return {**out, "result": "refused",
                    "reason": f"opening is {skew:.0f} deg off the asked bearing (max {MAX_SKEW_DEG}); "
                              "approach it more squarely"}
        if -s0 > MAX_APPROACH_M:
            return {**out, "result": "refused",
                    "reason": f"opening is {-s0:.2f} m away (max {MAX_APPROACH_M}); walk closer first"}
        if s0 > 0:
            return {**out, "result": "refused", "reason": "already past that opening"}
        if s0 + BODY_LENGTH_M / 2 > -ENTRY_ZONE_M and abs(e0) > (w_eff - BODY_WIDTH_M) / 2:
            return {**out, "result": "refused",
                    "reason": "too close to line up (nose at the opening and off-centre); "
                              "turn away, walk about 1 m out, and try again"}
        say(f"PASS  opening {w_eff:.2f} m, {-s0:.2f} m ahead, {e0:+.2f} m off-centre (+ = left), skew {skew:.0f} deg")
        if dry_run:
            return {**out, "result": "measured", "reason": "measure only - nothing moved; G would go"}

        trace, min_side = [], None
        try:
            # square up
            hdg_err = wrap180(math.degrees(math.atan2(geo["n"][1], geo["n"][0]) - psi))   # + = needs CCW (left)
            if abs(hdg_err) > ALIGN_TURN_DEG:
                turned = await self.nav.turn_by(-hdg_err)         # turn_by: + = clockwise
                say(f"PASS  squared up: turned {turned:+.1f} deg (asked {-hdg_err:+.1f})")

            t_line = time.monotonic()                      # line-up timeout counts from here
            seen_close, n_close, escapes = None, 0, 0
            from camcheck import CAMERA_LEG_M, MAX_OVERRIDES
            front_ok_until, overrides = -9.0, 0
            last_lidar, cells = None, None
            stall_t, stall_s = None, None
            tick = 1.0 / self.robot.rate_hz()
            n_tick = 0
            while True:
                await self.nav.pause(tick)
                now = time.monotonic()
                if now - t0 > TIMEOUT_S:
                    return self._stop(out, trace, min_side, "stopped", f"timed out after {TIMEOUT_S:.0f} s")
                if now - self.ranger.t > LIDAR_MAX_AGE_S:
                    return self._stop(out, trace, min_side, "stopped",
                                      f"lidar went quiet ({now - self.ranger.t:.1f} s old)")
                P, psi = self._pose()
                if self.ranger.t != last_lidar:
                    last_lidar = self.ranger.t
                    snap = self.ranger.snapshot()
                    cells = snap.odom_cells()
                    self._refine(geo, cells[0], cells[1], P, psi)
                n_, t_ = geo["n"], geo["t"]
                s = float((P - geo["C"]) @ n_)
                e = float((P - geo["C"]) @ t_)
                psi_n = math.atan2(n_[1], n_[0])
                herr = math.radians(wrap180(math.degrees(psi_n - psi)))      # + = needs CCW
                nose = s + BODY_LENGTH_M / 2

                tail = s - BODY_LENGTH_M / 2
                if tail >= EXIT_M:
                    # past the entry face; done once nothing is still beside him at the
                    # opening's width (a thick wall or a long gap has depth)
                    c_, s_ = math.cos(psi), math.sin(psi)
                    dx, dy = cells[0] - P[0], cells[1] - P[1]
                    a, b = dx * c_ + dy * s_, -dx * s_ + dy * c_
                    flank = (np.abs(a) <= BODY_LENGTH_M / 2) & (np.abs(b) <= geo["width_raw"] / 2 + 0.1)
                    if not flank.any() or tail >= EXIT_M + MAX_DEPTH_M:
                        return self._stop(out, trace, min_side, "through",
                                          f"through: tail {tail:.2f} m past the entry face"
                                          + ("" if not flank.any() else " (still flanked: a passage; stopped at the depth limit)"))

                cl, cr, cf = self._clearances(cells[0], cells[1], P, psi)
                self._last = (cells[0], cells[1], P, psi)
                if s < front_ok_until:
                    cf = None                          # camera said CLEAR for this leg
                close = (min(v for v in (cl, cr, 1.0) if v is not None) < CONTACT_M
                         or (cf is not None and cf < FRONT_STOP_M))
                if close and seen_close != last_lidar:       # one lidar window can be a blip:
                    seen_close, n_close = last_lidar, n_close + 1  # hold still, stop on the second
                elif not close:
                    n_close = 0
                if close and n_close < 2:
                    self.robot.drive(0, 0, 0)
                    continue
                for v in (cl, cr):
                    if v is not None:
                        min_side = v if min_side is None else min(min_side, v)
                if min(v for v in (cl, cr, 1.0) if v is not None) < CONTACT_M:
                    side = "left" if (cl is not None and cl < CONTACT_M) else "right"
                    other = cr if side == "left" else cl
                    if nose < -ENTRY_ZONE_M and (other is None or other > 0.08) and escapes < 25:
                        # not in the opening yet and room on the other side: edge away instead of stopping
                        escapes += 1
                        away = -1.0 if side == "left" else 1.0          # +t is left
                        vw = away * LAT_MIN * t_
                        c_, s_ = math.cos(psi), math.sin(psi)
                        self.robot.drive(float(vw[0] * c_ + vw[1] * s_), float(-vw[0] * s_ + vw[1] * c_), 0.0)
                        n_close = 0
                        continue
                    return self._stop(out, trace, min_side, "stopped",
                                      f"too close on the {side} ({min(x for x in (cl, cr) if x is not None):.3f} m)")
                if cf is not None and cf < FRONT_STOP_M:
                    if self.confirm is not None and overrides < MAX_OVERRIDES:
                        self.robot.drive(0, 0, 0)
                        t_ask = time.monotonic()
                        ok, why = await self.confirm(f"{cf:.2f} m in front of its nose, in a doorway")
                        t0 += time.monotonic() - t_ask      # the check doesn't eat the timeout
                        stall_t = None
                        if ok:
                            overrides += 1
                            front_ok_until = s + CAMERA_LEG_M
                            n_close = 0
                            continue
                        return self._stop(out, trace, min_side, "stopped",
                                          f"something {cf:.2f} m in front of the nose (camera agrees: {why})")
                    return self._stop(out, trace, min_side, "stopped",
                                      f"something {cf:.2f} m in front of the nose")

                # wide openings don't need precise centring: allow whatever offset still leaves 12 cm a side
                entry_tol = max(ENTRY_TOL_M, (geo["width_raw"] - geo.get("res", 0.05) - BODY_WIDTH_M) / 2 - 0.12)
                lined_up = abs(e) <= entry_tol and abs(math.degrees(herr)) <= ENTRY_HDG_DEG
                fwd = speed if (nose > -ENTRY_ZONE_M or lined_up) else 0.0
                lat = -_clamp_mag(e, K_LAT, LAT_DEAD_M, LAT_MIN, LAT_MAX)    # + = toward +t
                z = _clamp_mag(herr, K_YAW, math.radians(YAW_DEAD_DEG), Z_MIN, Z_MAX)
                vw = fwd * n_ + lat * t_
                c, si = math.cos(psi), math.sin(psi)
                x_cmd = float(vw[0] * c + vw[1] * si)
                y_cmd = float(-vw[0] * si + vw[1] * c)
                self.robot.drive(x_cmd, y_cmd, z)

                if fwd > 0:                                    # forward progress watchdog
                    if stall_t is None:
                        stall_t, stall_s = now, s
                    elif s - stall_s >= STALL_PROGRESS_M:
                        stall_t, stall_s = now, s
                    elif now - stall_t > STALL_S:
                        return self._stop(out, trace, min_side, "stopped",
                                          f"no forward progress for {STALL_S:.1f} s (obstacle avoidance "
                                          "holding him, or contact)")
                else:
                    stall_t = None
                    if now - t_line > 15 and nose < -ENTRY_ZONE_M:
                        return self._stop(out, trace, min_side, "stopped",
                                          f"could not line up in 15 s (offset {e:+.3f} m, heading {math.degrees(herr):+.1f} deg)")
                if n_tick % 3 == 0:
                    trace.append([round(now - t0, 2), round(s, 3), round(e, 3), round(math.degrees(herr), 1),
                                  round(fwd, 2), round(lat, 3), round(z, 3),
                                  None if cl is None else round(cl, 3), None if cr is None else round(cr, 3)])
                n_tick += 1
        finally:
            self.robot.drive(0, 0, 0)

    def _offenders(self):
        """Odom (x, y) of the cells that make a side or front stop: within CONTACT_M of his
        side, or within FRONT_STOP_M in front of the nose."""
        X, Y, P, psi = self._last
        c, s = math.cos(psi), math.sin(psi)
        dx, dy = X - P[0], Y - P[1]
        a, b = dx * c + dy * s, -dx * s + dy * c
        side = np.abs(b) - BODY_WIDTH_M / 2
        m = (np.abs(a) <= BODY_LENGTH_M / 2 + 0.05) & (side > -SELF_IGNORE_M) & (side < CONTACT_M)
        m |= (a > BODY_LENGTH_M / 2 - 0.02) & (a - BODY_LENGTH_M / 2 < FRONT_STOP_M) & (np.abs(b) <= BODY_WIDTH_M / 2)
        return np.stack([X[m], Y[m]], 1)

    def _stop(self, out, trace, min_side, result, reason):
        self.robot.drive(0, 0, 0)
        if self.viz is not None and result != "through":
            try:
                pts = self._offenders() if self._last is not None else None
                self.viz.stop_reason(time.time(), f"pass_gap {result}: {reason}", pts, self.nav.pose3()[0][2] - 0.15)
            except Exception:
                pass
        return {**out, "result": result, "reason": reason,
                "min_side_clearance_m": None if min_side is None else round(min_side, 3),
                "trace_cols": ["t", "along_m", "offset_m", "hdg_err_deg", "fwd", "lat", "yaw", "clear_l", "clear_r"],
                "trace": trace}
