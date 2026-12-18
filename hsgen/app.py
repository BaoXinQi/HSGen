"""Loopback-only web app and WAV endpoint. No patient audio or cloud services."""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import itertools
import json
from pathlib import Path
import threading
import traceback
import webbrowser

from .conditions import (
    DURATION_MIN, DURATION_MAX, HR_MIN, HR_MAX, TOKEN_MAPS, encode, support_count,
)
from .engine import Engine
from .spectral import SAMPLE_RATE, wav_bytes

ROOT = Path(__file__).resolve().parents[1]
MODEL = ROOT / "models" / "A-4000.pt"
META = ROOT / "models" / "A-4000.json"
DEFAULT_PORT = 8765
FILES = {
    "/": ("index.html", "text/html"),
    "/index.html": ("index.html", "text/html"),
    "/style.css": ("style.css", "text/css"),
    "/app.js": ("app.js", "text/javascript"),
}
FIELDS = {"hr", "site", "presence", "timing", "grade", "shape", "seed", "duration"}


def config(device):
    def options(field):
        return [v for v, code in TOKEN_MAPS[field].items() if code]

    support = []
    for site, timing, grade, shape in itertools.product(
        options("site"), *[[None, *options(k)] for k in ("timing", "grade", "shape")]
    ):
        support.append(dict(site=site, timing=timing, grade=grade, shape=shape,
                            n=support_count(site, "Present", timing, grade, shape)))
    return dict(model="HSGen · A-4000", ready=True, device=str(device),
                sample_rate=SAMPLE_RATE, duration=4, duration_min=DURATION_MIN,
                duration_max=DURATION_MAX, hr_min=HR_MIN, hr_max=HR_MAX,
                support=support, absent_support={s: support_count(s, "Absent") for s in options("site")})


def synthesis_request(payload):
    """Validate all UI fields before entering the inference queue."""
    if not isinstance(payload, dict) or set(payload) - FIELDS:
        raise ValueError("Invalid request fields.")
    seed, hr = payload.get("seed"), payload.get("hr")
    if type(seed) is not int or not 0 <= seed <= 2147483647:
        raise ValueError("Seed must be an integer between 0 and 2147483647.")
    if type(hr) is not int or not HR_MIN <= hr <= HR_MAX:
        raise ValueError(f"Heart rate must be an integer between {HR_MIN} and {HR_MAX}.")
    duration = payload.get("duration", 4)
    if type(duration) is not int or not DURATION_MIN <= duration <= DURATION_MAX:
        raise ValueError(f"Duration must be a whole number from {DURATION_MIN} to {DURATION_MAX} seconds.")
    labels = {key: payload.get(key) for key in ("site", "presence", "timing", "grade", "shape")}
    support_count(**labels)  # Validate the tokens. Unseen combinations remain available.
    return dict(hr=hr, seed=seed, duration=duration, **labels)


def parameters(payload):
    """Legacy four-second input tensor interface for the acoustic reference experiment."""
    spec = synthesis_request(payload)
    if spec.pop("duration") != 4:
        raise ValueError("Use Engine.synthesize for multi-window generation.")
    seed = spec.pop("seed")
    return spec["hr"], *encode(**spec), seed


class Server(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(self, engine, port):
        self.engine = engine
        self.lock = threading.Lock()
        self.config = json.dumps(config(engine.device), separators=(",", ":")).encode()
        super().__init__(("127.0.0.1", port), Handler)
        self.hosts = {f"{h}:{self.server_port}" for h in ("localhost", "127.0.0.1")}


class Handler(BaseHTTPRequestHandler):
    def setup(self):
        super().setup()
        self.connection.settimeout(10)

    def send(self, code, content, mime="application/json", headers=None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(len(content)))
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Content-Security-Policy",
                         "default-src 'none'; script-src 'self'; style-src 'self' 'unsafe-inline'; "
                         "connect-src 'self'; img-src 'self' data: blob:; media-src 'self' blob: data:; "
                         "object-src 'none'; base-uri 'none'; form-action 'none'; frame-ancestors 'none'")
        for key, val in (headers or {}).items():
            self.send_header(key, val)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(content)

    def fail(self, code, message):
        self.send(code, json.dumps({"error": message}).encode())

    def local(self):
        host = self.headers.get("Host", "")
        origin = self.headers.get("Origin")
        if host not in self.server.hosts or (origin is not None and origin != "http://" + host):
            self.fail(403, "Use the local HSGen page.")
            return False
        return True

    def do_GET(self):
        if not self.local():
            return
        path = self.path.partition("?")[0]
        if path == "/api/config":
            self.send(200, self.server.config)
        elif path in FILES:
            name, mime = FILES[path]
            self.send(200, (ROOT / "web" / name).read_bytes(), mime + "; charset=utf-8")
        else:
            self.fail(404, "No such endpoint.")

    do_HEAD = do_GET

    def do_POST(self):
        if not self.local():
            return
        if self.path != "/api/generate":
            return self.fail(404, "No such endpoint.")
        if self.headers.get_content_type() != "application/json":
            return self.fail(415, "Send JSON.")
        try:
            length = int(self.headers.get("Content-Length", "0"))
            if not 0 < length <= 2048 or self.headers.get("Transfer-Encoding"):
                return self.fail(413, "Invalid request size.")
            args = synthesis_request(json.loads(self.rfile.read(length).decode("utf-8")))
        except (ValueError, RecursionError, UnicodeError) as exc:
            return self.fail(400, str(exc))
        if not self.server.lock.acquire(blocking=False):
            return self.fail(429, "Another synthesis is running. Please retry shortly.")
        try:
            data = wav_bytes(self.server.engine.synthesize(**args))
        except Exception:
            traceback.print_exc()
            return self.fail(500, "Synthesis failed. Check the local server log.")
        finally:
            self.server.lock.release()
        filename = f"HSGen_{args['hr']}bpm_{args['site']}_{args['duration']}s_{args['seed']}.wav"
        self.send(200, data, "audio/wav", {"Content-Disposition": f'attachment; filename="{filename}"'})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--no-open", action="store_true", help="Do not launch a browser tab")
    args = parser.parse_args()
    if not 1 <= args.port <= 65535:
        parser.error("Choose a port from 1 to 65535.")
    if not MODEL.is_file():
        parser.error("Missing models/A-4000.pt. See README.md for model setup.")
    import torch

    torch.set_num_threads(min(4, torch.get_num_threads()))
    engine = Engine(MODEL, META, args.device)
    try:
        server = Server(engine, args.port)
    except OSError as exc:
        parser.error(f"Cannot bind the local port ({exc}). Try --port {args.port + 1}.")
    url = f"http://127.0.0.1:{server.server_port}/"
    print(f"HSGen A-4000 ({engine.device})  {url}  |  Ctrl+C to stop", flush=True)
    with server:
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
