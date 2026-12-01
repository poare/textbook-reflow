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


def _core(t):
    """A vertical range (pt) that certainly holds ink of this token."""
    if t.kind == "r":
        return t.y0, t.y1
    if t.font.startswith("CMEX"):
        return t.y0 - 0.5 * t.size, t.y0 - 0.1 * t.size
    return t.y0 + 0.05 * t.size, t.y0 + 0.4 * t.size


class Cropper:
    def __init__(self, pdf, work, body=10.0, size=10.0, raw=()):
        self.pdf, self.dir, self.body, self.scale = pdf, work / "pages", body, size / body
        self.dir.mkdir(parents=True, exist_ok=True)
        self.raw, self.problems, self.number = {}, [], []
        for t in raw:
            self.raw.setdefault(t.page, []).append(t)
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
        x0, x1 = min(t.x0 for t in toks) - 0.2, max(t.x1 for t in toks) + 0.15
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

    def _settle(self, page, box, reach=1.5):
        """Widen a box slightly, if needed, until no ink crosses its edges; says whether that worked."""
        ink = self.ink(page)
        h, w = ink.shape

        def px(b):
            return (max(1, int(b[0] * K)), max(1, int(h - b[3] * K)),
                    min(w - 2, int(np.ceil(b[2] * K))), min(h - 2, int(np.ceil(h - b[1] * K))))

        box = list(box)
        for _ in range(int(reach * K) + 1):
            l, t, r, b = px(box)
            cut = (bool((ink[t:b, l] & ink[t:b, l - 1]).any()), bool((ink[b, l:r] & ink[b + 1, l:r]).any()),
                   bool((ink[t:b, r] & ink[t:b, r + 1]).any()), bool((ink[t, l:r] & ink[t - 1, l:r]).any()))
            if not any(cut):
                return tuple(box), True
            for e, hit in enumerate(cut):
                if hit:
                    box[e] += (-1 if e < 2 else 1) / K
        return tuple(box), False

    def _verify(self, page, box, toks, siblings=None):
        """Problems with a crop: formula glyphs outside it, or other glyphs inside it."""
        x0, y0, x1, y1 = box
        # everything TeX wrote between the formula's first and last glyph is part of it
        raw = self.raw.get(page, [])
        where = {id(t): i for i, t in enumerate(raw)}
        at = [where[id(t)] for t in toks if id(t) in where]
        mine = set(map(id, toks)) | {id(t) for s in siblings or [] for t in s}
        if at:
            end = max(at) + 1
            while end < len(raw) and raw[end].font.startswith("CMEX") and raw[end].name.endswith(("ex", "bt", "mid")):
                end += 1
            mine |= {id(t) for t in raw[min(at):end]}
        for t in toks:
            if t.x0 < x0 - 0.5 or t.x1 > x1 + 0.5 or not y0 - 0.5 <= _core(t)[1] or not _core(t)[0] <= y1 + 0.5:
                return f"{t.name} lies outside the crop"
        for t in raw:
            if id(t) in mine or t.name in ("space", "visiblespace"):
                continue
            lo, hi = _core(t)
            if min(t.x1, x1) - max(t.x0, x0) > 0.7 and lo > y0 and hi < y1:
                return f"{t.name} from outside the formula is in the crop"
        return None

    def _fit(self, toks, inline, clamp):
        """Best box for these tokens, and what is wrong with it (None if nothing)."""
        page = toks[0].page
        box = self._box(toks, inline)
        if clamp:
            box = (box[0], max(box[1], clamp[0]), box[2], min(box[3], clamp[1]))
        settled, clean = self._settle(page, box)
        problem = self._verify(page, settled, toks)
        if not problem and clean:
            return settled, None
        return box, problem or "ink crosses the edge of the crop"

    def _pieces(self, toks, inline, clamp=None):
        """Boxes showing these tokens: one if possible, else slices that each keep to their own glyphs' height."""
        page = toks[0].page
        box, problem = self._fit(toks, inline, clamp)
        if not problem:
            return page, [box]
        if inline:
            slices = [[]]
            for t in sorted(toks, key=lambda t: t.x0):
                if slices[-1] and t.x0 >= max(u.x1 for u in slices[-1]) - 0.05:
                    slices.append([])
                slices[-1].append(t)
            boxes = []
            for k, part in enumerate(slices):
                lo, hi = self._extent(part)
                left = min(t.x0 for t in part) - (0.2 if k == 0 else 0)
                right = min(t.x0 for t in slices[k + 1]) if k + 1 < len(slices) else max(t.x1 for t in part) + 0.15
                boxes.append((left, lo, right, hi))
            fitted = [self._tighten(page, b, part) for b, part in zip(boxes, slices)]
            boxes = [b for b, _ in fitted]
            if all(ok for _, ok in fitted) and not any(self._verify(page, b, part, slices)
                                                       for b, part in zip(boxes, slices)):
                return page, boxes
        self.problems.append(problem)
        return page, [box]

    def _tighten(self, page, box, part):
        """Move the top and bottom edges in, no further than the glyphs' middles, until no ink crosses them."""
        ink = self.ink(page)
        h, w = ink.shape
        x0, y0, x1, y1 = box
        l, r = max(1, int(x0 * K)), min(w - 2, int(np.ceil(x1 * K)))
        low, high = min(_core(t)[0] for t in part), max(_core(t)[1] for t in part)
        while y1 > high:
            t = max(1, int(h - y1 * K))
            if not (ink[t, l:r] & ink[t - 1, l:r]).any():
                break
            y1 -= 1 / K
        while y0 < low:
            b = min(h - 2, int(np.ceil(h - y0 * K)))
            if not (ink[b, l:r] & ink[b + 1, l:r]).any():
                break
            y0 += 1 / K
        return (x0, y0, x1, y1), y1 > high and y0 < low

    def crop(self, source, display, toks):
        """LaTeX (math mode) showing these book tokens, or None. Sets self.problems and self.number."""
        self.problems, self.number = [], []
        if not toks:
            return None
        if display:
            number, body = _strip_number(source, toks)
            self.number = [t for t in toks if id(t) not in set(map(id, body))]
            toks = body
            if not toks:
                return None
            parts = []
            for page in sorted({t.page for t in toks}):
                _, boxes = self._pieces([t for t in toks if t.page == page], False)
                g = self._include(page, boxes[0])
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
            page, boxes = self._pieces(part, True, self._extent(part))
            out.append("".join(r"\raisebox{%.2fpt}{%s}" % ((b[1] - y) * self.scale * 1.00375, self._include(page, b))
                               for b in boxes))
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
