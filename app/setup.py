"""Fetch only fixed, hashed dependencies after the desktop consent screen."""
from pathlib import Path, PurePosixPath
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
COMPONENTS = json.loads(Path(__file__).with_name("components.json").read_text("utf-8"))
TOTAL = sum(c["bytes"] for c in COMPONENTS)
CACHE = ROOT / ".setup"
FFMPEG = ROOT / "tools" / "ffmpeg.exe"
RUNTIME = ROOT / "runtime"
READY = ROOT / ".ready"
BLOCK = 8 * 1024 * 1024
last = -1


def report(percent, message, force=False):
    global last
    val = int(percent)
    if force or val != last:
        print(f"{val}|{message}", flush=True)
        last = val


def verified(file, component):
    if file.exists() and file.stat().st_size == component["bytes"]:
        with file.open("rb") as f:
            return hashlib.file_digest(f, "sha256").hexdigest() == component["sha256"]
    return False


def download(part, item, completed):
    expected, url = item["bytes"], item["url"]
    label = "Downloading " + item["name"]
    failure = 0
    report(94*completed/TOTAL, label, True)
    while not part.exists() or part.stat().st_size < expected:
        pos = part.stat().st_size if part.exists() else 0
        headers = {"User-Agent": "LipScope-Windows/1.3", "Accept-Encoding": "identity"}
        if pos or expected > 100_000_000:
            headers["Range"] = f"bytes={pos}-{min(pos+BLOCK, expected)-1}"
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers=headers), timeout=45) as response:
                if response.status == 200:
                    pos = 0
                elif response.status != 206 or not response.headers.get("Content-Range", "").startswith(f"bytes {pos}-"):
                    raise OSError("Range request failed")
                written = 0
                with part.open("ab" if pos else "wb") as f:
                    while True:
                        data = response.read(256*1024)
                        if not data:
                            break
                        written += len(data)
                        if pos + written > expected:
                            raise ValueError("Unexpected file size for " + item["name"])
                        f.write(data)
                        report(94*(completed+pos+written)/TOTAL, label)
                if not written:
                    raise OSError("Incomplete response")
                failure = 0
        except (OSError, EOFError, TimeoutError) as exc:
            failure += 1
            if failure > 3:
                raise RuntimeError("Download failed for " + item["name"] + ". Check access to " +
                                   url.split("/")[2] + " and retry.") from exc
            report(94*(completed+pos)/TOTAL, "Reconnecting to download " + item["name"], True)
            time.sleep(failure*2)
    if not verified(part, item):
        part.unlink(missing_ok=True)
        raise ValueError("Verification failed for " + item["name"] + ". No unverified component was installed. Retry setup.")


def unpack(file, item):
    with zipfile.ZipFile(file) as packed:
        for record in packed.infolist():
            if record.is_dir():
                continue
            name = PurePosixPath(record.filename)
            if name.is_absolute() or ".." in name.parts or "\\" in record.filename or ":" in record.filename:
                raise ValueError("Invalid component path")
            # The pinned wheels use ordinary site-packages layout. No scripts are run.
            if name.parts[0].endswith(".data"):
                continue
            if item["type"] == "ffmpeg" and record.filename.startswith("imageio_ffmpeg/binaries/ffmpeg-") and name.suffix == ".exe":
                dest = FFMPEG
            else:
                dest = RUNTIME / name
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.resolve().is_relative_to(ROOT):
                raise ValueError("Invalid installation directory")
            with packed.open(record) as data, dest.open("wb") as f:
                shutil.copyfileobj(data, f)


def install():
    CACHE.mkdir(exist_ok=True)
    READY.unlink(missing_ok=True)
    (ROOT/"models").mkdir(exist_ok=True)
    RUNTIME.mkdir(exist_ok=True)
    progress = 0
    for item in COMPONENTS:
        path = CACHE / item["sha256"]
        model = item["type"] == "model"
        dest = ROOT / "models" / item["name"] if model else None
        if not model or not verified(dest, item):
            if not verified(path, item):
                if path.exists() and path.stat().st_size >= item["bytes"]:
                    path.unlink()
                download(path, item, progress)
            report(94*(progress+item["bytes"])/TOTAL, "Installing " + item["name"], True)
            if model:
                path.replace(dest)
            else:
                unpack(path, item)
        progress += item["bytes"]
    report(96, "Checking the video processor and English model...", True)
    ff = subprocess.run([str(FFMPEG), "-hide_banner", "-encoders"], capture_output=True, creationflags=0x08000000)
    if ff.returncode or b"libx264 " not in ff.stdout:
        raise RuntimeError("The video processor did not start. Re-extract the ZIP and try again.")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as scratch:
        options = {**os.environ, "MPLCONFIGDIR": scratch}
        check = subprocess.run([sys.executable, "-B", "-c",
            "import reader,mediapipe; reader.model(); reader.LipTracker().close()"],
            cwd=ROOT, env=options, capture_output=True, creationflags=0x08000000)
        if check.returncode:
            raise RuntimeError("The AI engine could not start. Check the Microsoft Visual C++ x64 runtime and use a short writable folder path. See Quick start.txt.")
    READY.write_text("1.3.0\n", encoding="ascii")
    for entry in COMPONENTS:
        (CACHE / entry["sha256"]).unlink(missing_ok=True)
    report(100, "Ready to analyze videos.", True)


if __name__ == "__main__":
    try:
        import msvcrt
        CACHE.mkdir(exist_ok=True)
        with (CACHE / "setup.lock").open("a+b") as lock:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                raise RuntimeError("Setup is already running in this folder.")
            install()
    except Exception as exc:
        print(f"0|{str(exc)[:210]}", flush=True)
        raise SystemExit(1)

