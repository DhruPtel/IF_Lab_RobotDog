#!/usr/bin/env python3
"""Every motion scenario from the 12-04 dog session, against the simulated Go2 (tests/sim.py).
No dog, no API. Each line PASS/FAIL; a collision is always a FAIL.

  .venv/bin/python tests/run_all.py            all
  .venv/bin/python tests/run_all.py gap walk   only these groups (gap, walk, through, turn)
"""
import asyncio
import math
import sys
import types
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from sim import BODY_LENGTH_M, Sim, World  # noqa: E402

import agent  # noqa: E402
import walk  # noqa: E402
from gap_pass import GapPass  # noqa: E402

RESULTS = []
LOG = Path(__file__).resolve().parent / "last_run.jsonl"


def report(name, ok, detail, sim):
    ok = ok and not sim.collided
    RESULTS.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name:<48} true min clear {sim.min_clear:5.3f}"
          f"{'  COLLIDED' if sim.collided else ''}  | {detail}", flush=True)


def fake_agent(sim):
    a = agent.Agent.__new__(agent.Agent)
    a.nav, a.ranger, a.robot, a.avoid, a.vmap, a.speed = sim.nav, sim.ranger, sim.robot, False, None, 0.3
    a.viz, a.confirm, a.minutes, a.deadline = None, None, None, None
    a.feed = types.SimpleNamespace(lidar_on=True)
    a.log_path = LOG
    return a


class Clutter(World):
    """Door ahead in a wall at x=1.5 plus chair legs behind him (decoy 'doors')."""
    def __init__(self):
        super().__init__(0.9, 0.2)
        extra = [self._samp(b) for b in [(-1.2, -1.0, 0.5, 0.7, 0, 0.8), (-1.2, -1.0, -0.3, -0.1, 0, 0.8),
                                          (-1.4, -1.2, 1.1, 1.3, 0, 0.8), (-0.6, -0.4, -1.0, -0.8, 0, 0.8)]]
        self.pts = np.concatenate([self.pts] + extra)
        band = (self.pts[:, 2] >= 0.15) & (self.pts[:, 2] <= 1.0)
        self.obst = self.pts[band][:, :2]


# ── gap_pass ─────────────────────────────────────────────────────────
async def gap_tests():
    cases = [("0.80 door, centred", 0.80, 0.0, 0.0, 0.0, False, "through"),
             ("0.55 door, 0.25 m left, 12 deg", 0.55, 0.0, 0.25, -12.0, False, "through"),
             ("0.60 door, 0.30 m right, -20 deg", 0.60, -0.2, -0.30, 20.0, False, "through"),
             ("1.40 door, 0.15 m off (wide: no fine centring)", 1.40, 0.0, 0.15, 0.0, False, "through"),
             ("0.36 door -> refuse", 0.36, 0.0, 0.0, 0.0, False, "refused"),
             ("0.60 door, box behind -> stop", 0.60, 0.0, 0.0, 0.0, True, "stopped")]
    for name, w, x, y, yaw, box, want in cases:
        sim = await Sim(World(w, box_after=box), x, y, yaw, 1).ready()
        bearing = -(math.degrees(math.atan2(0 - y, 1.55 - x)) - yaw)
        r = await GapPass(sim.nav, sim.ranger, sim.robot).run(bearing)
        await sim.stop()
        report(f"gap: {name}", r["result"] == want, f"{r['result']}: {r['reason'][:60]}", sim)


# ── guarded walk ─────────────────────────────────────────────────────
async def walk_tests():
    sim = await Sim(World(0.8, 1.2), 0.0, 0.0, 0.0, 1).ready()          # wall ahead at 1.5
    r = await walk.guarded_forward(sim.nav, sim.ranger, sim.robot, dist=3.0)
    await sim.stop()
    report("walk: wall ahead -> stop ~0.3 m short", r["result"] == "wall" and sim.x + BODY_LENGTH_M / 2 < 1.45,
           f"{r['result']} after {r['walked_m']} m", sim)
    sim = await Sim(World(0.8, 0.0), 0.0, 0.0, 0.0, 2).ready()          # through a door, open beyond
    r = await walk.guarded_forward(sim.nav, sim.ranger, sim.robot, dist=2.5)
    await sim.stop()
    report("walk: through 0.8 door, door frames don't stop", r["result"] == "done", f"{r['result']} {r['walked_m']} m", sim)
    sim = Sim(World(0.8, 0.0), 0.0, 0.0, 0.0, 3)                         # glass: physics wall, no lidar
    orig = sim.physics

    async def blocked():
        t = asyncio.ensure_future(orig())
        while not sim.quit.is_set():
            if sim.x + BODY_LENGTH_M / 2 >= 1.0:
                sim.x, sim.v[0] = 1.0 - BODY_LENGTH_M / 2, 0.0
            await asyncio.sleep(0.005)
        await t
    sim.physics = blocked
    await sim.ready()
    r = await walk.guarded_forward(sim.nav, sim.ranger, sim.robot, dist=2.0)
    await sim.stop()
    report("walk: invisible glass -> bump stop", r["result"] == "bumped", f"{r['result']} {r['walked_m']} m", sim)


# ── agent go_through ─────────────────────────────────────────────────
async def through_tests():
    for name, pose, args in (("go_through(): door ahead, 0.75 m off to the side, 45 deg", (0.6, -0.75, 45.0), {}),
                             ("go_through(8): rough bearing snaps to the mapped door", (0.3, -0.2, 15.0), {"bearing_deg": 8})):
        sim = await Sim(Clutter(), *pose, 4).ready()
        content, summary = await fake_agent(sim).tool("go_through", args)
        await sim.stop()
        report(f"agent: {name}", sim.x > 1.6 + BODY_LENGTH_M / 2, f"{summary}; dog x {sim.x:.2f}", sim)


# ── turns ────────────────────────────────────────────────────────────
async def turn_tests():
    sim = await Sim(World(0.8, -2.0), 1.15, 0.5, 90.0, 5).ready()      # wall 0.35 m beside him
    content, summary = await fake_agent(sim).tool("turn", {"degrees": 120})
    await sim.stop()
    report("turn: wall 0.35 m beside -> step away, then turn", "Turned 1" in content, content[:70], sim)
    sim = await Sim(World(0.8, 0.0), -1.0, 0.0, 0.0, 6).ready()
    errs = []
    for a in (10, -30, 45, -64, 90, -150):
        h0 = math.degrees(sim.yaw)
        await sim.nav.turn_by(a)
        await asyncio.sleep(0.5)
        errs.append(abs(-(math.degrees(sim.yaw) - h0) - a))
    await sim.stop()
    report("turn: accuracy (mean |err| < 2 deg)", sum(errs) / len(errs) < 2.0,
           f"mean {sum(errs) / len(errs):.2f} deg, worst {max(errs):.2f}", sim)


GROUPS = {"gap": gap_tests, "walk": walk_tests, "through": through_tests, "turn": turn_tests}


async def main(names):
    for n in names:
        await GROUPS[n]()
    print(f"\n{sum(RESULTS)}/{len(RESULTS)} passed")
    return 0 if all(RESULTS) else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main(sys.argv[1:] or list(GROUPS))))
