#!/usr/bin/env python3
"""Stream the dog's run log to the feed over the network.

Run this on the laptop that is driving the dog, from the repo root:

    python3 ui/live_server.py            # watches ./runs, port 8765

It follows the newest runs/*.jsonl as the agent writes it and streams every
line to anyone who opens the feed (Server-Sent Events on /events). When a new
run starts, viewers switch to it automatically.

Viewers open, on their own laptop (same Wi-Fi):

    ui/feed.html?live=http://<this laptop's IP>:8765

or, if this checkout still has ui/feed.html, just http://<IP>:8765/

Standard library only. Read-only: it never touches the dog.
"""
import argparse
import json
import socket
import sys
import time
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

UI_DIR = Path(__file__).resolve().parent
POLL = 0.3          # seconds between checks of the log
KEEPALIVE = 15      # seconds between keep-alive comments


def newest_log(runs: Path):
    logs = [p for p in runs.glob("*.jsonl") if p.is_file()]
    return max(logs, key=lambda p: p.stat().st_mtime) if logs else None


def lan_ips():
    ips = set()
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("10.255.255.255", 1))     # no packet is sent; picks the outgoing interface
        ips.add(s.getsockname()[0])
        s.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET):
            ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ip for ip in ips if not ip.startswith("127."))


class Handler(SimpleHTTPRequestHandler):
    runs: Path = Path("runs")

    def __init__(self, *a, **kw):
        super().__init__(*a, directory=str(UI_DIR), **kw)

    def log_message(self, fmt, *args):
        if args and "/events" in str(args[0]):
            print(f"[viewer] {self.client_address[0]} {fmt % args}")

    def end_headers(self):
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Cache-Control", "no-store")
        super().end_headers()

    def do_GET(self):
        if self.path.split("?")[0] == "/events":
            return self.events()
        if self.path in ("/", ""):
            if (UI_DIR / "feed.html").exists():
                self.send_response(302)
                self.send_header("Location", "/feed.html?live=")
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "text/plain; charset=utf-8")
            self.end_headers()
            self.wfile.write(b"Live feed server is up. Stream: /events\n")
            return
        return super().do_GET()

    def send_event(self, data, event=None):
        msg = (f"event: {event}\n" if event else "") + f"data: {data}\n\n"
        self.wfile.write(msg.encode())
        self.wfile.flush()

    def events(self):
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Connection", "keep-alive")
        self.end_headers()
        print(f"[viewer] {self.client_address[0]} connected")
        current, f, buf = None, None, ""
        last_sent = time.time()
        try:
            while True:
                latest = newest_log(self.runs)
                if latest is not None and latest != current:
                    if f:
                        f.close()
                    current, f, buf = latest, latest.open("r", encoding="utf-8", errors="replace"), ""
                    self.send_event(json.dumps({"file": latest.name}), event="run")
                    print(f"[viewer] {self.client_address[0]} following {latest.name}")
                    last_sent = time.time()
                if f:
                    chunk = f.read()
                    if chunk:
                        buf += chunk
                        *lines, buf = buf.split("\n")     # keep a half-written last line
                        for line in lines:
                            if line.strip():
                                self.send_event(line.strip())
                        last_sent = time.time()
                if time.time() - last_sent > KEEPALIVE:
                    self.wfile.write(b": keep-alive\n\n")
                    self.wfile.flush()
                    last_sent = time.time()
                time.sleep(POLL)
        except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
            print(f"[viewer] {self.client_address[0]} disconnected")
        finally:
            if f:
                f.close()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--runs", default="runs", help="folder the agent writes its .jsonl logs to (default ./runs)")
    ap.add_argument("--port", type=int, default=8765)
    args = ap.parse_args()
    sys.stdout.reconfigure(line_buffering=True)
    Handler.runs = Path(args.runs).resolve()
    Handler.runs.mkdir(exist_ok=True)
    srv = ThreadingHTTPServer(("0.0.0.0", args.port), Handler)
    srv.daemon_threads = True
    latest = newest_log(Handler.runs)
    print(f"Watching {Handler.runs}  (newest: {latest.name if latest else 'none yet'})")
    print("Viewers on the same Wi-Fi open feed.html with:")
    for ip in lan_ips() or ["<this laptop's IP>"]:
        print(f"    ?live=http://{ip}:{args.port}")
    print("Ctrl+C to stop.")
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
