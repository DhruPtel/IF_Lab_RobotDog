"""Tiny .env reader/writer (no external deps). Values are never printed."""
from pathlib import Path

ENV_PATH = Path(__file__).resolve().parent / ".env"


def load_env(path: Path = ENV_PATH) -> dict:
    env = {}
    if not path.exists():
        return env
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        env[k.strip()] = _value(v)
    return env


def _value(v):
    """Quoted: the text between the quotes, exactly. Unquoted: up to an inline
    comment, i.e. a '#' preceded by whitespace (dotenv convention), so
    `UNITREE_IP=1.2.3.4  # dog` is 1.2.3.4 while a key or password containing
    '#' with no space before it is kept whole."""
    v = v.strip()
    if len(v) >= 2 and v[0] in "\"'" and v[0] in v[1:]:
        return v[1:v.index(v[0], 1)]
    for i, ch in enumerate(v):
        if ch == "#" and i > 0 and v[i - 1] in " \t":
            return v[:i].rstrip()
    return v


def update_env(set_vars: dict, remove: tuple = (), path: Path = ENV_PATH) -> None:
    """Set/replace keys in set_vars, drop keys in remove, keep everything else."""
    lines = path.read_text().splitlines() if path.exists() else []
    out, seen = [], set()
    for line in lines:
        key = line.split("=", 1)[0].strip() if "=" in line else None
        if key in remove:
            continue
        if key in set_vars:
            out.append(f"{key}={set_vars[key]}")
            seen.add(key)
        else:
            out.append(line)
    out += [f"{k}={v}" for k, v in set_vars.items() if k not in seen]
    path.write_text("\n".join(out) + "\n")
    path.chmod(0o600)
