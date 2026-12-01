"""Corrected text -> PDF at the size of a device's screen."""
import json
import re
import subprocess
from pathlib import Path

DATA = Path(__file__).with_name("data")

# page width, page height, margin (inches)
DEVICES = {
    "paperwhite": (4.21, 5.60, 0.15),       # Kindle Paperwhite 12: 1264 x 1680, 300 ppi
    "move": (3.61, 6.42, 0.12),             # reMarkable Paper Pro Move: 954 x 1696, 264 ppi
}


def parse_device(s):
    if s in DEVICES:
        return s, DEVICES[s]
    m = re.fullmatch(r"([\d.]+)x([\d.]+)", s)
    if not m:
        raise ValueError(f"unknown device {s!r}: use {', '.join(DEVICES)}, or WxH in inches")
    return s, (float(m[1]), float(m[2]), 0.13)


def build(ast, work, pdf, out, device, size, title):
    w, h, margin = device
    stem = "book_" + re.sub(r"\W", "_", Path(out).stem)
    link = work / "book.pdf"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(Path(pdf).resolve())
    tex = work / f"{stem}.tex"
    subprocess.run(["pandoc", "-f", "json", "-s", "-t", "latex", "-o", str(tex),
                    "-H", str(DATA / "header.tex"), "-L", str(DATA / "fit.lua"),
                    "-V", f"geometry:paperwidth={w}in,paperheight={h}in,margin={margin}in",
                    "-V", f"fontsize={size}pt", "-V", "pagestyle=empty", "-V", "hidelinks=true",
                    "-M", f"title-meta={title}"],
                   input=json.dumps(ast), text=True, check=True)
    made = work / f"{stem}.pdf"
    made.unlink(missing_ok=True)
    for _ in range(2):                              # second pass for bookmarks
        subprocess.run(["lualatex", "-interaction=nonstopmode", tex.name], cwd=work,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log = (work / f"{stem}.log").read_text(errors="replace")
    if not made.exists():
        raise RuntimeError(f"lualatex produced no PDF; see {work / (stem + '.log')}")
    made.replace(out)
    shrunk = [float(b) / float(a) for a, b in re.findall(r"FITDISP ([\d.]+)pt ([\d.]+)pt", log)]
    return {"errors": len(re.findall(r"^!", log, re.M)), "shrunk": len(shrunk), "smallest": min(shrunk, default=1.0),
            "missing_glyphs": sorted(set(re.findall(r"Missing character: There is no (\S+)", log)))}
