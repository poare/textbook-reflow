"""Corrected text -> PDF at the size of a device's screen."""
import json
import re
import shutil
import subprocess
from pathlib import Path

from . import numbers

DATA = Path(__file__).with_name("data")

# ---------------------------------------------------------------------------------------------------------
# E-readers. To add yours, add a line: a name, then the screen's width, height and margin in inches,
# upright. Width is the screen's pixels across divided by its pixels per inch (ppi); height likewise.
# Without a line here, --device 1404x1872@226 (pixels and ppi) or --device 6.2x8.3 (inches) works too.
# TOP leaves room at the top of every page, in lines of text, for a toolbar that the reader shows there.
# ---------------------------------------------------------------------------------------------------------
DEVICES = {
    "paperwhite": (4.21, 5.60, 0.15),       # Kindle Paperwhite 12: 1264 x 1680, 300 ppi
    "move": (3.61, 6.42, 0.12),             # reMarkable Paper Pro Move: 954 x 1696, 264 ppi
}
TOP = {"move": 2}                           # the Move's toolbar covers about two lines
MARGIN = 0.13                               # inches, for a screen given on the command line


SIZES = (8, 9, 10, 11, 12, 14, 17, 20)            # what the extarticle class offers


FOLDERS = {"move": "remarkable-move"}              # output folder, where it differs from the device name


def parse_device(s, margin=None, top=None):
    """(name, (width, height, margin, top)) from a name in DEVICES, WxH in inches, or WxH@ppi in pixels.

    top: lines of text to leave empty at the top of each page (default: TOP for the device, else 0)."""
    top = TOP.get(s, 0) if top is None else top
    if s in DEVICES:
        w, h, m = DEVICES[s]
        return s, (w, h, m if margin is None else margin, top)
    m = re.fullmatch(r"([\d.]+)x([\d.]+)(?:@([\d.]+))?", s)
    if not m:
        raise ValueError(f"unknown device {s!r}: use {', '.join(DEVICES)}, WxH in inches, or WxH@ppi in pixels")
    ppi = float(m[3] or 1)
    return s, (round(float(m[1]) / ppi, 3), round(float(m[2]) / ppi, 3), MARGIN if margin is None else margin, top)


def mark_chunks(asts):
    """Join chunk ASTs, leaving an invisible mark where each begins so that check.final can find it."""
    whole = dict(asts[0][1], blocks=[])
    for n, ast in asts:
        mark = r"\pdfliteral page{/CHUNK%d BMC EMC}" % n
        blocks = list(ast["blocks"])
        if blocks and blocks[0]["t"] == "Para":         # inline, so that a paragraph can run on across chunks
            blocks[0] = {"t": "Para", "c": [{"t": "RawInline", "c": ["latex", mark]}] + blocks[0]["c"]}
        else:
            blocks.insert(0, {"t": "RawBlock", "c": ["latex", r"\leavevmode" + mark if not blocks else mark]})
        whole["blocks"] += blocks
    return whole


def build(ast, work, pdf, out, device, size, title, tables=""):
    """tables: from numbers.tables, once it is known which pages of the book each page of the output holds."""
    w, h, margin, *top = device
    stem = "book_" + re.sub(r"\W", "_", Path(out).parent.name + "_" + Path(out).stem)
    link = work / "book.pdf"
    if link.is_symlink():
        link.unlink()
    link.symlink_to(Path(pdf).resolve())
    body = subprocess.run(["pandoc", "-f", "json", "-t", "latex", "--wrap=none", "-L", str(DATA / "fit.lua")],
                          input=json.dumps(ast), capture_output=True, text=True, check=True).stdout
    body = body.replace("\\endhead\n", "\\endfirsthead\n\\endhead\n")     # no repeated heading when a table crosses a page
    tex = work / f"{stem}.tex"
    head = (DATA / "book.tex").read_text()
    title = re.sub(r"[^\w\s.,()-]", " ", title)
    for a, b in (("SIZE", size), ("WIDTH", w), ("HEIGHT", h), ("GEOMETRY", numbers.geometry(margin, numbers.gap(top, size))),
                 ("TITLE", title), ("PREAMBLE", numbers.PREAMBLE), ("TABLES", tables)):
        head = head.replace(f"@{a}@", str(b))
    tex.write_text(head + body + "\n\\end{document}\n")
    made = work / f"{stem}.pdf"
    made.unlink(missing_ok=True)
    for _ in range(2):                              # second pass for bookmarks
        subprocess.run(["pdflatex", "-interaction=nonstopmode", tex.name], cwd=work,
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    log = (work / f"{stem}.log").read_text(errors="replace")
    if not made.exists():
        raise RuntimeError(f"pdflatex produced no PDF; see {work / (stem + '.log')}")
    shutil.move(made, out)
    shrunk = [float(b) / float(a) for a, b in re.findall(r"FITDISP ([\d.]+)pt ([\d.]+)pt", log)]
    over = [float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide", log)]
    return {"errors": re.findall(r"^! (.*)", log, re.M), "shrunk": len(shrunk), "smallest": min(shrunk, default=1.0),
            "overfull": [x for x in over if x > margin * 72.27 - 2],
            "missing_glyphs": sorted(set(re.findall(r"Missing character: There is no (\S+)", log)))}
