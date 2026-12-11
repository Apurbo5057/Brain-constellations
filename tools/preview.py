"""Screenshots of the page for visual QA: interactive modes + selected video frames.
    python tools/preview.py <web_dir> <out_dir> [video times...]"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from browser import chrome_page, serve  # noqa: E402

web, out = Path(sys.argv[1]), Path(sys.argv[2])
times = [float(t) for t in sys.argv[3:]] or [2, 5, 8, 12, 17, 23, 28.5]
out.mkdir(parents=True, exist_ok=True)
with serve(web) as base:
    with chrome_page(1600, 900) as pg:
        for name, q, wait in [("explore", "", 2500), ("hear", "?group=hear", 2500),
                              ("see", "?group=see", 2500),
                              ("stimulus", "?mode=stimulus&group=hear_left", 3500),
                              ("dropout", "?mode=dropout", 9500)]:
            pg.goto(f"{base}/index.html{q}")
            pg.wait_for_timeout(wait)
            pg.screenshot(path=str(out / f"ui_{name}.png"))
    with chrome_page(1080, 1350) as pg:
        pg.goto(f"{base}/index.html?video=1&w=1080&h=1350")
        pg.wait_for_function("window.__ready === true")
        fps, k = 30, 0
        for i in range(int(max(times) * fps) + 1):
            t = i / fps
            pg.evaluate(f"window.__render({t})")
            if k < len(times) and t >= times[k] - 1e-6:
                pg.screenshot(path=str(out / f"video_{times[k]:04.1f}.png"))
                k += 1
print("ok")
