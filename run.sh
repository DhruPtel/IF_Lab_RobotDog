#!/usr/bin/env bash
# Usage:
#   ./run.sh           keyboard driving   (drive.py)
#   ./run.sh agent [--avoid] [--viz] "goal"   tool-use agent (agent.py); avoidance OFF unless --avoid
#   ./run.sh four      4 random moves, smoke test (four_moves.py)
#   ./run.sh avoidtest [--doorway]   measure avoidance ON vs OFF (avoid_test.py)
#   ./run.sh record [--viz] [--seconds N]   read-only: record sensors + probe on-dog SLAM topics (record.py)
#   ./run.sh ready     after a power cycle: wait until every subsystem is up (ready.py)
#   ./run.sh check     read-only health check: request replies + telemetry (health_check.py)
#   ./run.sh probe     read-only lidar/camera check (sensors_probe.py)
#   ./run.sh viz runs/<ts>-agent.jsonl   replay a run in the Rerun web viewer (viz.py)
#   ./run.sh ranges    read-only: dog's range_obstacle vs our lidar ranges, 1/s (ranges.py)
#   ./run.sh turntest  turn accuracy, asked vs turned; turns in place (turntest.py)
#   ./run.sh camcal    camera calibration with a checkerboard; read-only (camcal.py)
#   ./run.sh fov       superseded FOV cross-check; stands and turns (fov.py)
#   ./run.sh speedcal  does move(T) cover speed*T? walks forward per SPACE (speedcal.py)
#   ./run.sh camdist --height 0.XX   camera-only distance experiment; stands, no walking (camdist.py)
#   ./run.sh doortest [--scan-only]   scan room, list objects + doors (lidar), confirm, go through (doortest.py)
#   ./run.sh slam runs/<ts>-record.sensors   offline loop-closure SLAM on a recording (slam.py; uses .venv-slam)
#   ./run.sh walk [--dist M] [--viz]   guarded straight walk: stops for walls in his lane and bumps (walk.py)
#   ./run.sh stairs [--viz]   walk UP the stairs ahead, a few steps more, stop (stairs.py) - never for stairs down
#   ./run.sh say ["text"]   text to speech through the dog's speaker; no motion (say.py)
# Extra args pass through, e.g.  ./run.sh drive --mode ap
#                                ./run.sh probe --mode sta --ip 172.20.10.11
set -euo pipefail
cd "$(dirname "$(readlink -f "$0")")"
source .venv/bin/activate
cmd=drive
case "${1:-}" in
  drive|agent|record|four|avoidtest|ready|check|probe|viz|ranges|fov|speedcal|camdist|camcal|turntest|say|slam|doortest|walk|stairs) cmd=$1; shift ;;
  ""|-*) ;;                      # no command, or only flags (./run.sh --avoid): drive
  *) echo "run.sh: unknown command '$1' - not starting anything (drive.py would stand the dog up)." >&2
     echo "commands: drive agent record four avoidtest ready check probe viz ranges fov speedcal camdist camcal turntest say slam doortest walk stairs" >&2
     exit 2 ;;
esac
case "$cmd" in
  drive)     script=drive.py ;;
  agent)     script=agent.py ;;
  record)    script=record.py ;;
  four)      script=four_moves.py ;;
  avoidtest) script=avoid_test.py ;;
  ready)     script=ready.py ;;
  check)     script=health_check.py ;;
  probe)     script=sensors_probe.py ;;
  viz)       script=viz.py ;;
  ranges)    script=ranges.py ;;
  fov)       script=fov.py ;;
  speedcal)  script=speedcal.py ;;
  camdist)   script=camdist.py ;;
  camcal)    script=camcal.py ;;
  turntest)  script=turntest.py ;;
  say)       script=say.py ;;
  slam)      script=slam.py ;;
  doortest)  script=doortest.py ;;
  walk)      script=walk.py ;;
  stairs)    script=stairs.py ;;
esac
# If the script is killed hard, put the terminal back to normal anyway.
trap 'stty sane 2>/dev/null || true' EXIT
python "$script" "$@"
