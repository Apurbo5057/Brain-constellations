"""Drive the installed Chrome over CDP (Playwright's own launch protocol does not match
every Chrome release). GPU WebGL through ANGLE/D3D11. Profile + temp files stay on E:."""
import contextlib
import functools
import http.server
import shutil
import socket
import subprocess
import tempfile
import threading
import time
from pathlib import Path

from playwright.sync_api import sync_playwright

CHROME = [r"C:\Program Files\Google\Chrome\Application\chrome.exe",
          r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe"]
SCRATCH = Path(__file__).resolve().parents[2] / "tmp"


def _free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


@contextlib.contextmanager
def serve(directory):
    port = _free_port()
    h = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(directory))
    h.log_message = lambda *a, **k: None
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), h)
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{port}"
    finally:
        srv.shutdown()


@contextlib.contextmanager
def chrome_page(width, height):
    exe = next(c for c in CHROME if Path(c).exists())
    SCRATCH.mkdir(exist_ok=True)
    prof = tempfile.mkdtemp(prefix="chrome-", dir=SCRATCH)
    port = _free_port()
    proc = subprocess.Popen([exe, "--headless=new", f"--remote-debugging-port={port}",
                             "--use-angle=d3d11", "--ignore-gpu-blocklist", "--hide-scrollbars",
                             "--force-device-scale-factor=1", f"--window-size={width},{height}",
                             f"--user-data-dir={prof}", "about:blank"],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        with sync_playwright() as p:
            for _ in range(60):
                try:
                    b = p.chromium.connect_over_cdp(f"http://127.0.0.1:{port}")
                    break
                except Exception:
                    time.sleep(0.25)
            pg = b.contexts[0].new_page()
            pg.set_viewport_size({"width": width, "height": height})
            pg.on("pageerror", lambda e: print("[page error]", e))
            pg.on("console", lambda m: print("[console]", m.text) if m.type == "error" else None)
            yield pg
            b.close()
    finally:
        proc.terminate()
        proc.wait(10)
        shutil.rmtree(prof, ignore_errors=True)
