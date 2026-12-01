"""Replace flagged formulas by vector crops of the book's own PDF."""
import re
import subprocess
from functools import lru_cache

import numpy as np
from PIL import Image

from .glyphs import DIGITS

DPI = 300
K = DPI / 72
NUMBER = re.compile(r"(?:\\quad\s*\((\d[\d.]*[a-z]?)\)|\((\d+\.\d[\d.]*[a-z]?)\))\s*$")


class Cropper:
    def __init__(self, pdf, work, body=10.0, size=10.0):
        self.pdf, self.dir, self.body, self.scale = pdf, work / "pages", body, size / body
        self.dir.mkdir(parents=True, exist_ok=True)
        self.ink = lru_cache(maxsize=8)(self._ink)

    def _ink(self, page):
        png = self.dir / f"{page:04d}.png"
        if not png.exists():
            subprocess.run(["pdftoppm", "-r", str(DPI), "-gray", "-png", "-singlefile", "-f", str(page),
                            "-l", str(page), str(self.pdf), str(png.with_suffix(""))], check=True)
        return np.array(Image.open(png).convert("L")) < 150

    def _box(self, toks, inline):
        """Bounding box (pt) of the ink of these tokens."""
        ink = self.ink(toks[0].page)
        h = ink.shape[0]
        x0, x1 = min(t.x0 for t in toks) - 0.4, max(t.x1 for t in toks) + 0.6
        top, bottom = max(t.y1 for t in toks) + 0.6 * self.body, min(t.y0 for t in toks)
        cols = ink[:, max(0, int(x0 * K)):int(x1 * K)].any(1)
        gap = int((1.0 if inline else 2.0) * K)

        def grow(row, step):
            last = row
            while 0 < row < h - 1 and abs(row - last) <= gap:
                if cols[row]:
                    last = row
                row += step
            return last

        r0 = grow(min(h - 1, max(0, int(h - top * K))), -1)
        r1 = grow(min(h - 1, max(0, int(h - bottom * K))), 1)
        return x0, (h - r1) / K - 0.6, x1, (h - r0) / K + 0.4

    def _include(self, page, box):
        x0, y0, x1, y1 = box
        return (r"\includegraphics[page=%d,pagebox=mediabox,viewport=%.2f %.2f %.2f %.2f,clip,scale=%.4f]{%s}"
                % (page, x0, y0, x1, y1, self.scale, "book.pdf"))

    def crop(self, source, display, toks):
        """LaTeX (math mode) showing these book tokens, or None."""
        if not toks:
            return None
        if display:
            number, toks = _strip_number(source, toks)
            if not toks:
                return None
            parts = []
            for page in sorted({t.page for t in toks}):
                g = self._include(page, self._box([t for t in toks if t.page == page], False))
                parts.append(r"\vcenter{\hbox{%s}}" % g)
            body = parts[0] if len(parts) == 1 else r"\begin{gathered}%s\end{gathered}" % r"\\".join(parts)
            return body + (r" \quad (%s)" % number if number else "")
        # inline: one piece per line of the book
        lines = [[]]
        for t in toks:
            last = lines[-1][-1] if lines[-1] else None
            if last and (t.page != last.page or (t.x0 < last.x0 - 6 * self.body and t.y0 < last.y0)):
                lines.append([])
            lines[-1].append(t)
        out = []
        for part in lines:
            main = [t.y0 for t in part if t.kind == "g" and t.size > 0.85 * self.body and not t.font.startswith("CMEX")]
            y = main[0] if main else part[0].y0
            x0, y0, x1, y1 = self._box(part, True)
            lo, hi = self._extent(part)
            y0, y1 = max(y0, lo), min(y1, hi)
            g = self._include(part[0].page, (x0, y0, x1, y1))
            out.append(r"\raisebox{%.2fpt}{%s}" % ((y0 - y) * self.scale * 1.00375, g))
        return r"\allowbreak ".join(out)

    def _extent(self, toks):
        """Lowest and highest ink these glyphs can have, so a crop cannot reach neighbouring lines."""
        lo, hi = [], []
        for t in toks:
            if t.kind == "r":
                lo.append(t.y0 - 0.5)
                hi.append(t.y1 + 0.5)
            elif t.font.startswith("CMEX"):             # these hang below their reference point
                drop = next((h for s, h in _EX_DROP if t.name.endswith(s)), 1.4)
                lo.append(t.y0 - drop * t.size)
                hi.append(t.y0 + (0.75 if t.name.startswith(("tilde", "hat")) else 0.1) * t.size)
            else:
                lo.append(t.y0 - 0.26 * t.size)
                hi.append(t.y0 + 0.76 * t.size)
        return min(lo) - 0.3, max(hi) + 0.3


# depth of CMEX glyphs in em, by the end of their names
_EX_DROP = [("bigg", 2.4), ("Bigg", 3.0), ("Big", 1.8), ("big", 1.2), ("text", 1.15), ("tp", 1.8), ("bt", 1.8),
            ("mid", 1.8), ("ex", 0.6), ("display", 2.3), ("wide", 0.0), ("wider", 0.0), ("widest", 0.0)]


def _strip_number(source, toks):
    """Separate an equation number from a display's tokens."""
    m = NUMBER.search(source)
    if not m:
        return None, toks
    number = m[1] or m[2]
    want = ["parenleft"] + [c for c in number] + ["parenright"]
    char = {**DIGITS, "period": "."}

    def is_number(part):
        return [t.name if t.name.startswith("paren") else char.get(t.name, t.name) for t in part] == want

    n = len(want)
    if is_number(toks[-n:]):
        return number, toks[:-n]
    if is_number(toks[:n]):
        return number, toks[n:]
    return number, toks
