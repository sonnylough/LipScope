"""LipScope's private, single-window loopback service for Windows."""
import json
import logging
import os
import re
import secrets
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import webbrowser
from concurrent.futures import CancelledError
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlsplit

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"
BASE = "/" + secrets.token_urlsafe(24) + "/"
HIDE = getattr(subprocess, "CREATE_NO_WINDOW", 0)
FFMPEG = str(ROOT / "tools" / "ffmpeg.exe")
MIME = {"index.html": "text/html; charset=utf-8", "app.css": "text/css",
        "app.js": "text/javascript", "behavior.js": "text/javascript", "evidence.js": "text/javascript",
        "icons.svg": "image/svg+xml",
        "logo.svg": "image/svg+xml"}


class Session:
    def __init__(self, folder):
        self.folder = Path(folder)
        self.lock = threading.RLock()
        self.stop = threading.Event()
        self.status = dict(state="idle", progress=0)
        self.media = None
        self.result = None
        self.proc = None
        self.last_seen = time.monotonic()

    def update(self, fraction, message):
        with self.lock:
            self.status.update(progress=min(.995, max(self.status.get("progress", 0), fraction)), message=message)

    def start(self, state, title):
        with self.lock:
            if self.status["state"] == "working":
                raise ValueError("Wait for the current task to finish.")
            self.stop.clear()
            self.status = dict(state="working", task=state, message=title, progress=0)

    def cancel(self):
        with self.lock:
            self.stop.set()
            if self.proc and self.proc.poll() is None:
                self.proc.kill()

    def worker(self, fn, *args):
        try:
            fn(*args)
            self.status = dict(state="done", progress=1)
        except Exception as exc:
            if self.stop.is_set() or isinstance(exc, CancelledError):
                self.status = dict(state="cancelled", progress=0)
            else:
                logging.exception("Processing error")
                message = str(exc) if isinstance(exc, ValueError) else (
                    "Processing failed. Try a shorter clip or restart LipScope.")
                self.status = dict(state="error", message=message)

    def transcode(self, raw):
        # Use a silent constant-rate proxy for both playback and neural inference.
        output = self.folder / (secrets.token_hex(8) + ".mp4")
        cmd = [FFMPEG, "-nostdin", "-hide_banner", "-loglevel", "info", "-nostats",
               "-progress", "pipe:1", "-protocol_whitelist", "file",
               "-format_whitelist", "mov,matroska,webm,avi,mpeg,mpegts,asf,flv,m4v,h264,hevc,ogg",
               "-i", str(raw), "-map", "0:v:0", "-an", "-sn", "-dn", "-map_metadata", "-1",
               "-vf", "fps=25,scale=w='min(1920,iw)':h='min(1920,ih)':force_original_aspect_ratio=decrease:force_divisible_by=2,setsar=1",
               "-vcodec", "libx264", "-threads", "4", "-pix_fmt", "yuv420p",
               "-preset", "veryfast", "-crf", "15", "-movflags", "+faststart", str(output)]
        try:
            self.update(.01, "Preparing silent preview")
            if not Path(FFMPEG).is_file():
                raise ValueError("The video processor is missing. Reopen LipScope.exe to restore it.")
            duration = 0.
            with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                  stdin=subprocess.DEVNULL, creationflags=HIDE,
                                  text=True, encoding="utf-8", errors="replace") as proc:
                self.proc = proc
                for line in proc.stdout:
                    if self.stop.is_set():
                        proc.kill()
                        raise CancelledError()
                    if "Duration: " in line:
                        match = re.search(r"Duration: (\d+):(\d+):([\d.]+)", line)
                        if match:
                            h, m, s = map(float, match.groups())
                            duration = 3600*h+60*m+s
                    if line.startswith("out_time_us=") and duration and line[12:].strip().isdigit():
                        self.update(int(line[12:]) / 1e6 / duration, "Preparing silent preview")
                code = proc.wait()
            if self.stop.is_set():
                raise CancelledError()
            if code or not output.is_file() or output.stat().st_size < 900:
                raise ValueError("This video could not be opened. Try an MP4, MOV, MKV or WebM file.")
            with self.lock:
                old = self.media
                self.media = output
                self.result = None
            if old:
                try:
                    old.unlink(missing_ok=True)
                except PermissionError:
                    pass
        finally:
            self.proc = None
            raw.unlink(missing_ok=True)
            if output != self.media:
                output.unlink(missing_ok=True)

    def run(self, options):
        if not self.media:
            raise ValueError("Import a video before analyzing.")
        from reader import analyze
        res = analyze(self.media, start=options["start"], end=options["end"],
                      target=options.get("target"), progress=self.update,
                      cancelled=self.stop.is_set, expert_text=options.get("expert"))
        self.result = json.dumps(res, separators=(",", ":"), allow_nan=False).encode()


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def headers_for(self, code, mime, n, extra=None):
        self.send_response(code)
        self.send_header("Content-Type", mime)
        self.send_header("Content-Length", str(n))
        self.send_header("Cache-Control", "no-store")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Content-Security-Policy", "default-src 'self'; style-src 'self' 'unsafe-inline'; frame-ancestors 'none'; object-src 'none'; base-uri 'none'")
        for k, v in (extra or {}).items():
            self.send_header(k, str(v))
        self.end_headers()

    def send(self, obj, code=200, mime="application/json"):
        b = obj if isinstance(obj, bytes) else json.dumps(obj).encode()
        self.headers_for(code, mime, len(b))
        self.wfile.write(b)

    def route(self):
        path = urlsplit(self.path).path
        host = "127.0.0.1:" + str(self.server.server_port)
        if (self.headers.get("Host") != host or not path.startswith(BASE) or
                self.headers.get("Origin", "http://" + host) != "http://" + host):
            self.send({}, 403)
            return None
        session.last_seen = time.monotonic()
        return path[len(BASE):] or "index.html"

    def video(self):
        if not session.media:
            return self.send({}, 404)
        with open(session.media, "rb") as stream:
            length = os.fstat(stream.fileno()).st_size
            first, last, status = 0, length-1, 200
            headers = {"Accept-Ranges": "bytes"}
            request = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
            if request:
                first, end = request.groups()
                first = int(first)
                last = min(int(end), last) if end else last
                if last < first:
                    return self.headers_for(416, "video/mp4", 0, {"Content-Range": f"bytes */{length}"})
                status = 206
                headers["Content-Range"] = f"bytes {first}-{last}/{length}"
            n = last - first + 1
            self.headers_for(status, "video/mp4", n, headers)
            stream.seek(first)
            while n > 0:
                part = stream.read(min(n, 256 * 1024))
                if not part:
                    break
                self.wfile.write(part)
                n -= len(part)

    def do_GET(self):
        name = self.route()
        if not name:
            return
        try:
            if name in MIME:
                self.send((WEB/name).read_bytes(), mime=MIME[name])
            elif name == "media":
                self.video()
            elif name == "status":
                with session.lock:
                    self.send(dict(session.status, media=bool(session.media), results=session.result is not None))
            elif name == "result" and session.result:
                self.send(session.result)
            elif name == "ping":
                self.send({})
            else:
                self.send({}, 404)
        except (ConnectionError, FileNotFoundError):
            pass

    def do_POST(self):
        name = self.route()
        if not name:
            return
        if self.headers.get("X-LipScope") != "local":
            return self.send({}, 403)
        try:
            size = int(self.headers.get("Content-Length", 0))
            if name == "import":
                if size < 1:
                    raise ValueError("This file is empty.")
                if size * 2 > shutil.disk_usage(session.folder).free:
                    raise ValueError("Not enough free space for a local working copy.")
                session.start(name, "Opening video")
                raw = session.folder / (secrets.token_hex(8) + ".input")
                try:
                    with open(raw, "xb") as f:
                        remaining = size
                        while remaining:
                            part = self.rfile.read(min(remaining, 1024 * 1024))
                            if not part or session.stop.is_set():
                                raise ConnectionAbortedError()
                            f.write(part)
                            remaining -= len(part)
                except Exception:
                    raw.unlink(missing_ok=True)
                    session.status = dict(state="cancelled")
                    raise
                threading.Thread(target=session.worker, args=(session.transcode, raw), daemon=True).start()
            elif name == "analyze" and 0 < size < 1024:
                options = json.loads(self.rfile.read(size))
                session.start(name, "Starting the visual speech model")
                threading.Thread(target=session.worker, args=(session.run, options), daemon=True).start()
            elif name == "cancel":
                session.cancel()
            else:
                return self.send({}, 404)
            self.send({"ok": True})
        except ValueError as exc:
            self.send({"message": str(exc)}, 400)
        except ConnectionError:
            pass
        except OSError:
            self.send({"message": "Could not create a temporary copy. Check free disk space."}, 500)


def window_size():
    """Fit a 16:9 window to the Windows work area, excluding the taskbar."""
    units = 100  # 1600 x 900 on larger desktops.
    if sys.platform == "win32":
        import ctypes
        from ctypes.wintypes import RECT
        area = RECT()
        if ctypes.windll.user32.SystemParametersInfoW(0x0030, 0, ctypes.byref(area), 0):
            units = min(units, (area.right - area.left) // 16, (area.bottom - area.top) // 9)
    return 16 * units, 9 * units


def launch(url):
    for env, app in [("ProgramFiles(x86)", "Microsoft/Edge/Application/msedge.exe"),
                     ("ProgramFiles", "Google/Chrome/Application/chrome.exe")]:
        browser = Path(os.environ.get(env, "")) / app
        if browser.is_file():
            width, height = window_size()
            subprocess.Popen([str(browser), "--app=" + url, f"--window-size={width},{height}"],
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            return
    webbrowser.open(url)


if __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="LipScope-", ignore_cleanup_errors=True) as folder:
        os.environ["MPLCONFIGDIR"] = folder
        os.environ["GLOG_minloglevel"] = "2"
        logging.basicConfig(filename=str(Path(folder)/"session.log"), level=logging.ERROR)
        session = Session(folder)
        with ThreadingHTTPServer(("127.0.0.1", 0), Handler) as server:
            server.timeout = 1.
            url = f"http://127.0.0.1:{server.server_port}" + BASE
            if "--test" in sys.argv:
                print(url, flush=True)
            else:
                launch(url)
            while time.monotonic() - session.last_seen < 125:
                server.handle_request()
            session.cancel()
            for _ in range(80):
                if session.status["state"] != "working":
                    break
                time.sleep(.1)

