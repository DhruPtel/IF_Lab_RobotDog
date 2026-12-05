"""Camera confirmation for lidar stops: the lidar proposes, the camera confirms.

When a guarded motion (walk.guarded_forward, gap_pass) wants to stop for something
in his lane, it asks confirm(): Claude looks at the current forward camera frame and
answers CLEAR or BLOCKED for the floor strip straight ahead. CLEAR lets him continue
one short leg (CAMERA_LEG_M) with the lidar lane check suspended; the bump stop stays
on. BLOCKED, an unreadable answer, or no camera frame = stay stopped.

API failures follow the project rule (llm.py): they raise ApiFatal, which stops the
dog loudly - never fall back to moving blind.

Why (2026-12-04): in the lab doorway the lidar reported things the camera showed
were not there (overhead voxels, floor noise, the door-frame base); he refused a
doorway that was open for 2 m.
"""
import time

import anthropic

from llm import ApiFatal, describe

MODEL = "claude-haiku-5-5"     # same model the agent uses (agent.MODEL); fast, cheap per check
EFFORT = "low"
CAMERA_LEG_M = 0.3             # distance he may cover on one camera "CLEAR" before re-checking
MAX_OVERRIDES = 8              # per motion; after that the lidar's word stands

PROMPT = """This is the lower part of the forward camera image of a small quadruped robot (a Unitree Go2), mounted about 0.3 m above the floor, wide-angle lens. The robot is 0.31 m wide and 0.40 m tall. Its lidar says something may be in its path {what}.

Look at the floor directly ahead in the middle of the image (the robot's width, the next ~1 m). Is there a physical object there that the robot would walk into?
- Ignore things higher than about 0.5 m above the floor (the robot walks under them).
- Ignore door frames and walls at the left and right edges if the middle is open.
- A wall, furniture, a box, a bag, a person's legs, or a step directly ahead in the middle = BLOCKED.
- Flat things lying on the floor, under about 5 cm (a book, paper, a cable, a mat edge, a threshold strip) = CLEAR: the robot steps over them.
- Only the NEXT METRE matters: the floor nearest the bottom of the image. A wall or object that is further away (it looks small, with plenty of open floor between it and the bottom of the image) = CLEAR.
- If the image is dark, blurred, or you cannot tell, answer BLOCKED.

Answer with exactly one word first, CLEAR or BLOCKED, then one short sentence saying what you see ahead."""


DROP_PROMPT = """This is the forward camera of a small quadruped robot (0.31 m wide, camera 0.3 m above the floor). It is about to walk straight ahead about {dist:.1f} m.

Is there a staircase going DOWN, a step down, a ledge, or any drop-off in the floor along its path (the middle of the image) within that distance? Stairs going up, walls and furniture do not count here - only places where the floor drops away.

Answer with exactly one word first, DROP or SAFE, then one short sentence."""


LOWER_FROM = 0.35      # keep the image from this fraction of its height down (the near floor)
SEND_WIDTH = 320


def lower_part(jpeg_b64):
    """Crop to the lower part of the frame and shrink it: what the next metre looks like."""
    import base64
    import io
    from PIL import Image
    img = Image.open(io.BytesIO(base64.standard_b64decode(jpeg_b64))).convert("RGB")
    w, h = img.size
    img = img.crop((0, int(h * LOWER_FROM), w, h))
    img = img.resize((SEND_WIDTH, round(img.height * SEND_WIDTH / img.width)))
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=80)
    return base64.standard_b64encode(buf.getvalue()).decode()


class CameraConfirm:
    """confirm(what) -> (clear: bool, reason: str). One Claude call per lidar stop."""

    def __init__(self, nav, client, log=None, say=None, save_dir=None):
        self.nav, self.client = nav, client
        self.save_dir = save_dir              # each checked frame saved here, named by time and answer
        self.log = log or (lambda **k: None)
        self.say = say or (lambda m: None)
        self.calls = 0

    async def __call__(self, what=""):
        full = self.nav.jpeg_b64()
        if full is None:
            return False, "no camera frame"
        jpeg = lower_part(full)                  # only the next metre matters; smaller = faster
        self.calls += 1
        t0 = time.monotonic()
        try:
            resp = await self.client.messages.create(
                model=MODEL, max_tokens=2048, output_config={"effort": EFFORT},
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg}},
                    {"type": "text", "text": PROMPT.format(what=what)}]}])
        except anthropic.APIError as e:
            raise ApiFatal(f"camera confirm call failed: {describe(e)}") from e
        if resp.stop_reason == "refusal":
            return False, "camera check refused"
        text = " ".join(b.text for b in resp.content if b.type == "text").strip()
        first = text.split()[0].strip(".,:;*").upper() if text else ""
        clear = first == "CLEAR"
        reason = text[:200] or "(empty answer)"
        dt = time.monotonic() - t0
        self.say(f"CAMERA {'CLEAR' if clear else 'BLOCKED'} ({dt:.1f} s): {reason}")
        saved = None
        if self.save_dir is not None:
            import base64
            from pathlib import Path
            Path(self.save_dir).mkdir(parents=True, exist_ok=True)
            saved = Path(self.save_dir) / f"{int(time.time() * 1000)}-{'CLEAR' if clear else 'BLOCKED'}.jpg"
            saved.write_bytes(base64.standard_b64decode(jpeg))
        self.log(event="camera_confirm", what=what, clear=clear, answer=reason, seconds=round(dt, 2),
                 frame=None if saved is None else str(saved))
        return clear, reason


    async def drop_ahead(self, dist):
        """Before a walk: (drop: bool, reason). The lidar cannot see stairs going down on
        the lab's polished floor (12-04: floor points continue past the stair edge, and the
        floor's reflection puts more points 'below the floor' than the stairs do)."""
        jpeg = self.nav.jpeg_b64()
        if jpeg is None:
            return False, "no camera frame"
        t0 = time.monotonic()
        try:
            resp = await self.client.messages.create(
                model=MODEL, max_tokens=2048, output_config={"effort": EFFORT},
                messages=[{"role": "user", "content": [
                    {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg", "data": jpeg}},
                    {"type": "text", "text": DROP_PROMPT.format(dist=dist)}]}])
        except anthropic.APIError as e:
            raise ApiFatal(f"camera drop-off check failed: {describe(e)}") from e
        text = " ".join(b.text for b in resp.content if b.type == "text").strip()
        first = text.split()[0].strip(".,:;*").upper() if text else ""
        drop = first != "SAFE"
        dt = time.monotonic() - t0
        self.say(f"CAMERA {'DROP-OFF' if drop else 'no drop-off'} ({dt:.1f} s): {text[:160]}")
        self.log(event="camera_dropoff", dist=dist, drop=drop, answer=text[:200], seconds=round(dt, 2))
        return drop, text[:200]
