"""Stage 3: render the LinkedIn video. Serves web/, opens the page in video mode in your
installed Chrome, renders every frame deterministically (window.__render(t)), and pipes
the screenshots to ffmpeg -> out/brain_constellations.mp4 (1080x1350, 30 fps, H.264).

    python record.py [--fps 30] [--w 1080] [--h 1350]
"""
import argparse
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "tools"))
from browser import chrome_page, serve  # noqa: E402

WEB, OUT = ROOT / "web", ROOT / "out"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fps", type=int, default=30)
    ap.add_argument("--w", type=int, default=1080)
    ap.add_argument("--h", type=int, default=1350)
    ap.add_argument("--stills", action="store_true", help="only save a few PNG stills")
    args = ap.parse_args()
    OUT.mkdir(exist_ok=True)
    with serve(WEB) as base, chrome_page(args.w, args.h) as page:
        page.goto(f"{base}/index.html?video=1&w={args.w}&h={args.h}")
        page.wait_for_function("window.__ready === true", timeout=60000)
        dur = page.evaluate("window.__duration")
        n = int(dur * args.fps)
        if args.stills:
            for i in range(n):
                t = i / args.fps
                page.evaluate(f"window.__render({t})")
                if i % (args.fps * 2) == 0 or i == n - 1:
                    page.screenshot(path=str(OUT / f"still_{t:05.1f}.png"))
            return
        mp4 = OUT / "brain_constellations.mp4"
        ff = subprocess.Popen([
            imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error",
            "-f", "image2pipe", "-framerate", str(args.fps), "-c:v", "png", "-i", "-",
            "-c:v", "libx264", "-preset", "slow", "-crf", "16", "-pix_fmt", "yuv420p",
            "-movflags", "+faststart", str(mp4)], stdin=subprocess.PIPE)
        for i in range(n):
            page.evaluate(f"window.__render({i / args.fps})")
            ff.stdin.write(page.screenshot(type="png"))
            if i % args.fps == 0:
                print(f"frame {i}/{n}", flush=True)
            if i == int(n * 0.97):
                page.screenshot(path=str(OUT / "poster.png"))
        ff.stdin.close()
        ff.wait()
    print("wrote", mp4)


if __name__ == "__main__":
    main()
