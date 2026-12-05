"""Reflow a scanned book without OCR of the math: cut its lines into pieces of ink and set them in shorter lines.

Every blob of ink is assigned to a text line by its position relative to the baselines. Lines are cut at word
gaps and TeX breaks the pieces into new lines. Displays and figures are kept whole. The searchable text layer is
used only to tell words from math (where to break) and to drop hyphens at line ends; nothing is printed from it.
"""
import os
import re
import shutil
import subprocess
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import ndimage

from . import figures, numbers

DATA = Path(__file__).with_name("data")
DPI = 600
PT = DPI / 72
LABEL = re.compile(r"^([(\[]?([a-z]|\d{1,2}|[Il])[)\].]|\d{1,2}\.\d{1,2}\*?$)")
PAD = 2                         # pixels of white around every piece
NUMBER = re.compile(r"^\(?\d{1,3}(\.\d{1,3})*\.?\)?$")
HYPHENS = "-­‐¬"


@dataclass
class Blob:
    id: int
    x0: int
    y0: int
    x1: int
    y1: int

    @property
    def h(self):
        return self.y1 - self.y0

    @property
    def w(self):
        return self.x1 - self.x0


@dataclass
class Line:
    page: int
    base: int
    blobs: list
    words: list = field(default_factory=list)
    kind: str = "text"              # text, head, display, figure
    image: str = ""
    segments: list = field(default_factory=list)
    texts: list = field(default_factory=list)
    indent: float = 0.0
    left: int = 0
    right: int = 0
    column: int = 0
    whole: bool = False             # several rows of one formula
    leader: bool = False            # a line of a table of contents, or another with something at the right margin
    frame: tuple = ()               # a figure's box on the page
    tag: bool = False               # the number of a display

    def box(self):
        return (min(b.x0 for b in self.blobs), min(b.y0 for b in self.blobs),
                max(b.x1 for b in self.blobs), max(b.y1 for b in self.blobs))

    @property
    def x0(self):
        return min(b.x0 for b in self.blobs)

    @property
    def x1(self):
        return max(b.x1 for b in self.blobs)

    @property
    def font(self):
        return float(np.median([w[3] - w[1] for w in self.words])) if self.words else 0.0


@dataclass
class Page:
    number: int
    lines: list
    total: int
    stray: int = 0
    suspects: list = field(default_factory=list)
    furniture: int = 0
    edge: int = 0
    edge_letters: int = 0
    angle: float = 0.0
    moved: int = 0
    misfits: list = field(default_factory=list)
    specks: list = field(default_factory=list)
    halves: list = field(default_factory=list)


# ---------------------------------------------------------------- reading a page

def page_words(pdf, page, em):
    """[(x0, y0, x1, y1, text)] of the searchable text layer, in pixels."""
    out = subprocess.run(["pdftotext", "-bbox", "-f", str(page), "-l", str(page), str(pdf), "-"],
                         capture_output=True, text=True).stdout
    words = []
    for m in re.finditer(r'<word xMin="([\d.-]+)" yMin="([\d.-]+)" xMax="([\d.-]+)" yMax="([\d.-]+)">(.*?)</word>', out):
        t = m[5].replace("&lt;", "<").replace("&gt;", ">").replace("&amp;", "&").replace("&quot;", '"').replace("&apos;", "'")
        words.append(tuple(float(m[i]) * PT for i in range(1, 5)) + (t,))
    tall = float(np.median([w[3] - w[1] for w in words])) if words else 0
    if tall > 1.6 * em:                         # some text layers have boxes several lines high
        k = 0.5 * em / tall
        words = [(a, (b + d) / 2 - k * (d - b) + 0.15 * em, c, (b + d) / 2 + k * (d - b) + 0.15 * em, s) for a, b, c, d, s in words]
    return words


def page_gray(pdf, page):
    """Gray image of one page, straightened, and the angle it was turned by."""
    p = subprocess.run(["pdftoppm", "-r", str(DPI), "-gray", "-f", str(page), "-l", str(page), str(pdf)],
                       capture_output=True, check=True).stdout
    gray = Image.open(BytesIO(p)).convert("L")
    angle = skew(np.array(gray) < 128)
    if abs(angle) > 0.04:
        ink = Image.fromarray(np.array(gray) >= 128).convert("L")
        gray = ink.rotate(angle, Image.BILINEAR, fillcolor=255) if (np.array(gray) > 250).mean() > 0.5 else \
            gray.rotate(angle, Image.BILINEAR, fillcolor=255)
    return np.array(gray), angle


def page_ink(pdf, page):
    """Boolean image of one page (True where there is ink), and the angle it was turned by."""
    gray, angle = page_gray(pdf, page)
    return gray < 128, angle


def skew(ink, limit=1.2):
    """Rotation (degrees) that makes the rows of text sharpest."""
    small = np.array(Image.fromarray(ink).convert("L").resize((ink.shape[1] // 6, ink.shape[0] // 6), Image.BOX))
    h, w = small.shape
    img = Image.fromarray(small)
    score = lambda a: float((np.diff(np.asarray(img.rotate(a, Image.BILINEAR), float)[h // 12:-h // 12, w // 8:-w // 8].sum(1)) ** 2).sum())
    best = max(np.arange(-limit, limit + 0.01, 0.2), key=score)
    for step in (0.06, 0.02):
        best = max(best + step * np.arange(-4, 5), key=score)
    return float(best) if score(best) > 1.02 * score(0.0) else 0.0


def scanner_edge(blobs, shape, em):
    """Dark streaks and shadows along the edge of the page."""
    h, w = shape
    m = 0.3 * DPI
    out = []
    for b in blobs:
        streak = max(b.h / max(1, b.w), b.w / max(1, b.h)) > 12 and max(b.h, b.w) > 8 * em and (b.x0 < 1.6 * m or b.x1 > w - 1.6 * m)
        if streak or b.x0 <= 2 or b.x1 >= w - 2 or b.y0 <= 2 or b.y1 >= h - 2:
            out.append(b)
    return out


def label(ink):
    lab, _ = ndimage.label(ink, structure=np.ones((3, 3)))
    area = np.bincount(lab.ravel())
    blobs = []
    for i, s in enumerate(ndimage.find_objects(lab), 1):
        if area[i] >= 12:                       # smaller specks are scanner noise
            blobs.append(Blob(i, s[1].start, s[0].start, s[1].stop, s[0].stop))
    return lab, blobs


def estimate_em(blobs):
    """Type size in pixels, from the x-height of the letters."""
    h = [b.h for b in blobs if 0.6 < b.h / max(1, b.w) < 2 and 12 < b.h < 160]
    if len(h) < 100:
        return None
    counts = ndimage.gaussian_filter1d(np.bincount(h, minlength=170).astype(float), 1.5)
    return float(counts.argmax()) / 0.498


def find_baselines(blobs, em, height):
    """Baselines chosen together: strong rows of letter feet, preferring the page's regular line pitch."""
    hist = np.zeros(height + 1)
    for b in blobs:
        tall = b.h > 0.85 * em and b.h > 1.9 * b.w
        if 0.3 * em < b.h < 1.7 * em and b.w < 1.9 * em and not tall and b.h <= 2.3 * max(1, b.w):
            hist[b.y1] += 2.5 if 0.36 * em < b.h < 0.56 * em else 0.7
    s = ndimage.gaussian_filter1d(hist, 3 * em / 83) * 7.5 * em / 83
    cand = [y for y in range(3, len(s) - 3) if s[y] > 1.2 and s[y] == s[y - 3:y + 4].max() and s[y] > s[y - 1]]
    if not cand:
        return []
    strong = [y for y in cand if s[y] > 0.5 * np.percentile(s[cand], 85)]
    gaps = [b - a for a, b in zip(strong, strong[1:]) if 0.95 * em < b - a < 1.45 * em]
    pitches = [v for v, _ in Counter(round(d / 3) * 3 for d in gaps).most_common(2)]
    usual = np.median(s[strong])
    best, back = [0.0] * len(cand), [-1] * len(cand)
    for k, y in enumerate(cand):
        best[k] = s[y]
        for q in range(k - 1, -1, -1):
            d = y - cand[q]
            if d < 0.9 * em:
                continue
            if d > 8 * em and best[k] > s[y]:
                break
            v = best[q] + s[y] + (0.8 * min(s[y], usual) if any(abs(d - p) <= 4 for p in pitches) else 0)
            if v > best[k]:
                best[k], back[k] = v, q
    out, k = [], int(np.argmax(best))
    while k >= 0:
        out.append(cand[k])
        k = back[k]
    return out[::-1]


def by_equals(bases, blobs, em):
    """Correct baselines that are really rows of scripts: full-size equals signs stand at a fixed height."""
    flat = sorted((c for c in blobs if c.h < 0.12 * em and 0.55 * em < c.w < 0.85 * em), key=lambda c: c.y0)
    feet = sorted((a.y0 + b.y1) / 2 + 0.26 * em for n, a in enumerate(flat) for b in flat[n + 1:n + 40]
                  if 0.1 * em < b.y0 - a.y0 and twins(a, b, em))
    rows = []
    for y in feet:
        if rows and y - rows[-1][-1] < 0.1 * em:
            rows[-1].append(y)
        else:
            rows.append([y])
    stood = lambda y: [c.y1 for c in blobs if abs(c.y1 - y) < 0.08 * em and 0.4 * em < c.h < 0.8 * em]
    rows = [int(np.median(stood(np.median(r)) or r)) for r in rows]         # on the letters' feet, if there are any
    out = list(bases)
    for y in rows:
        near = min(out, key=lambda b: abs(b - y))
        if 0.2 * em < abs(near - y) < 0.6 * em:
            stand = len(stood(y))
            if stand > 1 and sum(abs(c.y1 - near) < 0.08 * em and c.h > 0.56 * em for c in blobs) < stand:
                out[out.index(near)] = y
    for y in rows:
        if min(abs(b - y) for b in out) > 0.9 * em:
            out.append(y)
    return sorted(set(out))


def off_line(c, base, blobs, em):
    """Is this a full-size letter that does not stand on its line's baseline?"""
    if not (0.55 * em < c.h < 0.8 * em and 0.12 * em < c.w < 0.95 * em and c.h / c.w < 4):
        return False
    if base - 0.32 * em < c.y1 < base + 0.4 * em:
        return False
    # parts of fractions, and whatever stands beside a tall symbol, may be off the line
    for d in blobs:
        if d is not c and d.h > 1.15 * em and d.y0 - 0.2 * em < (c.y0 + c.y1) / 2 < d.y1 + 0.2 * em:
            return False
        if d is not c and d.w > 0.25 * em and d.h < 0.12 * em and d.x0 - 0.2 * em < (c.x0 + c.x1) / 2 < d.x1 + 0.2 * em \
                and max(d.y0 - c.y1, c.y0 - d.y1) < 0.6 * em:
            return False
    return True


def fractions(blobs, bases, em):
    """[(bar, baseline, parts)]: bars at the axis of a line with ink resting on them and hanging from them."""
    out = []
    flat = [c for c in blobs if c.h < 0.12 * em and c.w > 0.2 * em]
    equals = [(a.y0 + b.y1) / 2 for a in flat for b in flat if a.y0 < b.y0 and twins(a, b, em)]
    for c in flat:
        mid = (c.y0 + c.y1) / 2
        axis = min(bases, key=lambda b: abs(b - 0.25 * em - mid))
        if abs(axis - 0.25 * em - mid) > 0.16 * em and (abs(axis - 0.25 * em - mid) > 0.6 * em
                                                        or not any(abs(y - mid) < 0.06 * em for y in equals)):
            continue
        near = [d for d in blobs if d is not c and 0.2 * em < d.h < 1.6 * em
                and c.x0 - 0.1 * em < (d.x0 + d.x1) / 2 < c.x1 + 0.1 * em]
        above = [d for d in near if -0.05 * em < c.y0 - d.y1 < 0.5 * em]
        below = [d for d in near if -0.05 * em < d.y0 - c.y1 < 0.5 * em]
        if any(twins(c, d, em) for d in flat if d is not c) or any(
                abs(d.x0 - c.x0) < 0.1 * em and abs(d.x1 - c.x1) < 0.1 * em and d.h < 0.6 * em and gap(c, d) < 0.15 * em
                for d in above):
            continue                            # an equals sign, or the bar of an inclusion or inequality
        if above and below and max(d.x1 for d in above + below) - min(d.x0 for d in above + below) < c.w + 0.5 * em:
            parts = above + below
            parts += [d for d in blobs if d is not c and d not in parts and d.h < 0.5 * em
                      and c.x0 - 0.1 * em < (d.x0 + d.x1) / 2 < c.x1 + 0.1 * em and any(gap(d, p) < 0.12 * em for p in parts)]
            out.append((c, axis, parts))
    return out


def assign(blobs, bases, em, merge=True):
    """{baseline: blobs}; blobs far from every line are returned separately."""
    lines = {b: [] for b in bases}
    arr, stray = np.array(bases), []
    for c in blobs:
        mid = (c.y0 + c.y1) / 2
        k = int(np.argmin(abs(arr - 0.3 * em - mid)))
        if abs(arr[k] - 0.3 * em - mid) < 1.6 * em or c.h > 1.5 * em:
            lines[bases[k]].append(c)
        else:
            stray.append(c)
    # numerator, bar and denominator stay together
    owner = {c.id: b for b in bases for c in lines[b]}
    bars = fractions(blobs, bases, em)
    for bar, b, parts in bars:
        for c in [bar] + parts:
            if owner.get(c.id, b) != b:
                lines[owner[c.id]].remove(c)
            elif c.id not in owner:
                stray.remove(c)
            else:
                continue
            lines[b].append(c)
            owner[c.id] = b
    bars = {bar.id for bar, *_ in bars}
    # an overline belongs to whatever is right below it
    flat = [c for c in blobs if c.w > 0.35 * em and c.h < 0.12 * em]
    for b in bases:
        for c in [c for c in lines[b] if c in flat and c.id not in bars and (c.y1 < b - 0.2 * em or c.y0 > b + 0.1 * em)]:
            if any(d is not c and abs(d.x0 - c.x0) < 0.08 * em and abs(d.x1 - c.x1) < 0.08 * em
                   and abs(d.y0 - c.y0) < 0.35 * em for d in flat):
                continue                        # half of an equals sign
            under = [(d.y0, bb) for bb in bases for d in lines[bb] if d is not c and c.y1 - 2 <= d.y0 < c.y1 + 0.5 * em
                     and min(d.x1, c.x1) - max(d.x0, c.x0) > 0.1 * em and d.h > 0.2 * em]
            over = [c.y0 - d.y1 for bb in bases for d in lines[bb] if d is not c and -2 <= c.y0 - d.y1 < 0.3 * em
                    and min(d.x1, c.x1) - max(d.x0, c.x0) > 0.1 * em]
            if over and under and min(over) < min(under)[0] - c.y1:
                continue                        # the lower bar of a plus-minus, or an underline
            if under and min(under)[1] != b:
                lines[b].remove(c)
                lines[min(under)[1]].append(c)
    if not merge:
        return lines, stray
    # rows of limits, scripts and parts of fractions are not lines of their own
    letters = lambda b: sum(0.3 * em < c.h < 1.7 * em for c in lines[b])
    order = [b for b in bases if lines[b]]
    merged = True
    while merged:
        merged = False
        for a, b in zip(order, order[1:]):
            if b - a < 0.98 * em and min(letters(a), letters(b)) < 0.6 * max(letters(a), letters(b)):
                keep, drop = (a, b) if letters(a) >= letters(b) else (b, a)
                lines[keep] += lines.pop(drop)
                order.remove(drop)
                merged = True
                break
    return {b: lines[b] for b in order}, stray


def gap(a, b):
    return float(np.hypot(max(0, a.x0 - b.x1, b.x0 - a.x1), max(0, a.y0 - b.y1, b.y0 - a.y1)))


def twins(a, b, em):
    """The two bars of an equals sign."""
    flat = all(c.h < 0.12 * em and c.w > 0.25 * em for c in (a, b))
    return flat and abs(a.x0 - b.x0) < 0.08 * em and abs(a.x1 - b.x1) < 0.08 * em and abs(a.y0 - b.y0) < 0.35 * em


def suspects(lines, em):
    """Small blobs that sit much closer to another line's ink than to their own line's."""
    out = []
    items = [(c, n) for n, l in enumerate(lines) if l.kind != "figure" for c in l.blobs]
    if not items:
        return out
    box = np.array([(c.x0, c.y0, c.x1, c.y1) for c, _ in items], float)
    owner = np.array([n for _, n in items])
    for i, (c, n) in enumerate(items):
        base = lines[n].base
        mid = (c.y0 + c.y1) / 2
        if c.h > 0.6 * em or base - 0.5 * em < mid < base + 0.02 * em or lines[n].kind == "display":
            continue
        dx = np.maximum(0, np.maximum(box[:, 0] - c.x1, c.x0 - box[:, 2]))
        dy = np.maximum(0, np.maximum(box[:, 1] - c.y1, c.y0 - box[:, 3]))
        d = np.hypot(dx, dy)
        d[i] = 1e9
        own, other = d[owner == n].min(initial=1e9), d[owner != n].min(initial=1e9)
        # part of a script such as "n = 1" stays with the rest of it
        mates = any(d.h < 0.6 * em and d is not c and abs((d.y0 + d.y1) / 2 - mid) < 0.15 * em and d.w > 0.2 * em
                    and gap(c, d) < 0.28 * em for d in lines[n].blobs)
        if other < 0.12 * em and own > 2.2 * other + 0.06 * em and not (mates and c.h > 0.25 * em):
            out.append((c, lines[n], lines[int(owner[int(d.argmin())])]))
    return out


def find_gutter(blobs, em, width):
    """(x, y) of the white strip between two columns and of its upper end, or None."""
    if len(blobs) < 150:
        return None
    x0, x1 = np.percentile([b.x0 for b in blobs], 1), np.percentile([b.x1 for b in blobs], 99)
    y0, y1 = min(b.y0 for b in blobs), max(b.y1 for b in blobs)
    best = None
    for x in range(int(x0 + 0.35 * (x1 - x0)), int(x0 + 0.65 * (x1 - x0)), max(1, int(0.1 * em))):
        crossing = sorted(b.y0 for b in blobs if b.x0 < x + 0.4 * em and b.x1 > x - 0.4 * em)
        top = max([y for y in crossing if y < y0 + 0.16 * (y1 - y0)], default=y0 - 1)   # headers may cross it
        if any(y > top for y in crossing) or (y1 - top) < 0.6 * (y1 - y0):
            continue
        sides = [sum(b.y0 > top and (b.x1 < x) == left for b in blobs) for left in (True, False)]
        if min(sides) > 0.2 * len(blobs) and (best is None or abs(x - (x0 + x1) / 2) < abs(best[0] - (x0 + x1) / 2)):
            best = (x, top + 1.2 * em if top > y0 else y0 - 1)
    return best


def column_lines(blobs, words, number, em, vocab, height):
    """(text lines, left-over blobs) of one column."""
    bases = find_baselines(blobs, em, height)
    if not bases:
        return [], blobs
    bases = by_equals(bases, blobs, em)
    # a short line has too few letters to show up as a baseline: full-size letters that fit no baseline reveal it
    for _ in range(40):
        groups, stray = assign(blobs, bases, em, merge=False)
        letter = lambda c: 0.55 * em < c.h < 0.8 * em and 0.12 * em < c.w < 0.95 * em and c.h / c.w < 4
        off = sorted([c.y1 for b, cs in groups.items() for c in cs if off_line(c, b, cs, em)] + [c.y1 for c in stray if letter(c)])
        runs = []
        for y in off:
            if runs and y - runs[-1][-1] < 0.1 * em:
                runs[-1].append(y)
            else:
                runs.append([y])
        new = [int(np.median(r)) for r in sorted(runs, key=len, reverse=True)]
        new = next((y for y in new if min(abs(y - b) for b in bases) > 0.85 * em), None)
        if new is None:
            break
        bases = sorted(bases + [new])
    # on a short line a script can pose as the baseline: the capitals correct it
    for n, b in enumerate(bases):
        feet = [c.y1 for c in groups.get(b, []) if 0.6 * em < c.h < 0.78 * em and 0.3 * em < c.w < em]
        near = [c for c in groups.get(b, []) if 0.36 * em < c.h < 0.78 * em and abs(c.y1 - b) < 0.1 * em]
        if feet and len(near) <= 2 and len(groups[b]) < 12 and 0.15 * em < abs(np.median(feet) - b) < 0.5 * em \
                and np.ptp(feet) < 0.3 * em:
            bases[n] = int(np.median(feet))
    bases = sorted(set(bases))
    groups, stray = assign(blobs, bases, em)
    lines = []
    for b, cs in groups.items():
        if cs:
            ws = [w for w in words if abs((w[1] + w[3]) / 2 - (b - 0.28 * em)) < 0.5 * em or w[1] < b - 0.25 * em < w[3]]
            lines.append(Line(number, b, cs, ws))
    # rows beside a tall symbol (limits, parts of fractions) belong to that symbol's line
    merged = True
    while merged:
        merged = False
        for a in lines:
            if max(c.h for c in a.blobs) > 0.45 * em and any(
                    len(w[4]) > 2 and w[4].lower().strip(".,;:()") in vocab for w in a.words):
                continue
            small = max(c.h for c in a.blobs) < 0.85 * em and np.percentile([c.h for c in a.blobs], 80) < 0.6 * em and not any(
                abs(c.y1 - a.base) < 0.06 * em and 0.6 * em < c.h < 0.8 * em for c in a.blobs) and (
                sum(abs(c.y1 - a.base) < 0.06 * em and 0.46 * em < c.h < 0.8 * em for c in a.blobs) < 4)
            _, ay0, _, ay1 = a.box()
            for z in lines:
                if z is not a and len(a.blobs) <= len(z.blobs) and any(
                        (small and c.h > 1.25 * em and c.y0 - 0.5 * em < (ay0 + ay1) / 2 < c.y1 + 0.5 * em
                         and any(gap(c, d) < 0.5 * em for d in a.blobs))
                        or (c.h > 1.25 * em and c.y0 - 0.15 * em < (ay0 + ay1) / 2 < c.y1 + 0.15 * em)
                        or (small and c.h > 0.9 * em and c.w > 0.6 * em and abs(a.base - z.base) < 1.5 * em
                            and c.y0 - 0.7 * em < (ay0 + ay1) / 2 < c.y1 + 0.7 * em
                            and any(min(d.x1, c.x1 + 0.3 * em) > max(d.x0, c.x0 - 0.3 * em) for d in a.blobs)) for c in z.blobs):
                    z.blobs += a.blobs
                    z.words += [w for w in a.words if w not in z.words]
                    lines.remove(a)
                    merged = True
                    break
            if merged:
                break
    # what stands on or under a fraction bar belongs with the bar
    merged = True
    while merged:
        merged = False
        for l in lines:
            for bar in [c for c in l.blobs if c.w > 0.8 * em and c.h < 0.12 * em]:
                for z in lines:
                    if z is l or any(len(w[4]) > 2 and w[4].lower().strip(".,;:()") in vocab for w in z.words):
                        continue
                    near = [c for c in z.blobs if min(c.x1, bar.x1) - max(c.x0, bar.x0) > 0.5 * c.w
                            and -0.1 * em < max(bar.y0 - c.y1, c.y0 - bar.y1) < 0.55 * em]
                    if len(near) >= max(1, 0.25 * len(z.blobs)) and abs(z.base - l.base) < 1.6 * em:
                        l.blobs += z.blobs
                        l.words += [w for w in z.words if w not in l.words]
                        lines.remove(z)
                        merged = True
                        break
                if merged:
                    break
            if merged:
                break
    # a row of nothing but scripts is not a line
    for a in [l for l in lines if max(c.h for c in l.blobs) < 0.48 * em]:
        others = [(min(gap(c, d) for c in a.blobs for d in z.blobs), z.base, z) for z in lines if z is not a]
        if others and min(others)[0] < 0.4 * em:
            z = min(others)[2]
            z.blobs += a.blobs
            z.words += [w for w in a.words if w not in z.words]
            lines.remove(a)
    return [part for l in lines for part in split(l, em)], stray


def split(line, em):
    """A line with a wide gap and different baselines on either side of it is two lines."""
    segs = segments(line, em, 2.0)
    feet = lambda cs: [c.y1 for c in cs if 0.36 * em < c.h < 0.78 * em and 0.12 * em < c.w < 1.2 * em]
    for a, b in zip(segs, segs[1:]):
        sides = [[c for c in line.blobs if c.x1 <= a[1]], [c for c in line.blobs if c.x0 >= b[0]]]
        if not all(feet(s) for s in sides):
            continue
        small, big = sorted(sides, key=len)
        near = min(abs(f - np.median(feet(small))) for f in feet(big)) if len(big) < 12 else 0
        y = [float(np.median(feet(s))) for s in (small, big)]
        if any(c.h > 1.15 * em for c in small) or max(abs(f - y[0]) for f in feet(small)) > 0.12 * em:
            continue                            # more than a word or a number
        if abs(y[0] - y[1]) > 0.22 * em and abs(y[0] - line.base) > 0.22 * em or len(big) < 12 and near > 0.28 * em:
            out = []
            for s, base in ((small, int(y[0])), (big, line.base if len(feet(big)) > 3 else int(y[1]))):
                x0, x1 = min(c.x0 for c in s), max(c.x1 for c in s)
                out.append(Line(line.page, base, s, [w for w in line.words if x0 < (w[0] + w[2]) / 2 < x1]))
            return out
    return [line]


def long_rules(blobs, em):
    """Horizontal rules across the text that are not part of a formula or a table."""
    out = []
    for b in blobs:
        if b.w > 12 * em and b.h < 0.22 * em and not any(
                c is not b and c.x0 < b.x1 and b.x0 < c.x1 and max(c.y0 - b.y1, b.y0 - c.y1) < 0.45 * em for c in blobs):
            out.append(b)
    return out


def join_rows(lines, em, vocab):
    """Rows of one formula, such as numerators and denominators, that overlap in height become one line."""
    wordy = lambda l: sum(len(w[4]) > 2 and w[4].lower().strip(".,;:()") in vocab for w in l.words) > 1
    merged = True
    while merged:
        merged = False
        rows = [l for l in lines if l.kind != "figure" and not wordy(l)]
        for a in rows:
            for z in rows:
                if a is z or len(a.blobs) > len(z.blobs) or a.column != z.column:
                    continue
                (_, ay0, _, ay1), (_, zy0, _, zy1) = a.box(), z.box()
                if min(ay1, zy1) - max(ay0, zy0) > 0.3 * em and any(
                        gap(c, d) < 0.6 * em and min(c.y1, d.y1) - max(c.y0, d.y0) > -0.2 * em for c in a.blobs for d in z.blobs):
                    z.blobs += a.blobs
                    z.words += [w for w in a.words if w not in z.words]
                    lines.remove(a)
                    merged = z.whole = True
                    break
            if merged:
                break


def scripts_run(lines, em):
    """(marks, line, other line): groups of scripts that sit closer to another line's ink than to their own line's."""
    order = sorted((l for l in lines if l.kind != "figure"), key=lambda l: l.base)
    for n, l in enumerate(order):
        for low in (True, False):
            near = [z for z in (order[n + 1:n + 2] if low else order[max(0, n - 1):n]) if z.column == l.column]
            if not near or abs(near[0].base - l.base) > 2.2 * em:
                continue
            z, left = near[0], [c for c in l.blobs if c.h < 0.6 * em and (
                (c.y0 + c.y1) / 2 > l.base + 0.1 * em if low else (c.y0 + c.y1) / 2 < l.base - 0.66 * em)]
            tall = [d for d in z.blobs if d.h > 1.1 * em and d.w < 0.8 * em]
            while left:
                run, grew = [left.pop()], True
                while grew:
                    more = [c for c in left if any(gap(c, d) < 0.28 * em and min(c.y1, d.y1) - max(c.y0, d.y0) > -0.2 * em for d in run)]
                    grew = bool(more)
                    run += more
                    left = [c for c in left if c not in more]
                rest = [d for d in l.blobs if d not in run]
                if not rest:
                    continue
                # limits: just right of the foot or the head of an integral sign
                first = min(run, key=lambda c: c.x0)
                own = min(gap(c, d) for c in run for d in rest)
                if (len(run) > 1 or first.h > 0.25 * em) and any(gap(first, d) <= own and -0.3 * em < first.x0 - d.x1 < 0.3 * em
                       and abs((first.y0 + first.y1) / 2 - (d.y0 if low else d.y1)) < 0.4 * em for d in tall):
                    yield run, l, z
                    continue
                other = min(gap(c, d) for c in run for d in z.blobs)
                if len(run) > 1 and other < 0.15 * em and own > max(0.14 * em, 1.5 * other + 0.04 * em) or other < 0.3 * em and own > 3 * other + 0.1 * em:
                    yield run, l, z


def read_page(job):
    """Lines of one page, with each line's image saved; runs in a worker process."""
    pdf, number, work, em, vocab = job
    gray, angle = page_gray(pdf, number)
    ink = gray < 128
    lab, blobs = label(ink)
    page = Page(number, [], len(blobs), angle=angle)
    words = page_words(pdf, number, em)
    if abs(angle) > 0.04:                       # the text layer was made for the unrotated page
        t, cy, cx = np.radians(angle), ink.shape[0] / 2, ink.shape[1] / 2
        turn = lambda x, y: (cx + (x - cx) * np.cos(t) + (y - cy) * np.sin(t), cy - (x - cx) * np.sin(t) + (y - cy) * np.cos(t))
        words = [turn(w[0], (w[1] + w[3]) / 2) + turn(w[2], (w[1] + w[3]) / 2) + (w[3] - w[1], w[4]) for w in words]
        words = [(a, y - s / 2, b, y2 + s / 2, txt) for a, y, b, y2, s, txt in words]
    boxes = figures.find(gray, blobs, words, em, vocab, figures.embedded(pdf, number, DPI))
    within = lambda b, f: f[0] <= (b.x0 + b.x1) / 2 <= f[2] and f[1] <= (b.y0 + b.y1) / 2 <= f[3]
    groups, rest = [], blobs
    for f in boxes:
        groups.append((f, [b for b in rest if within(b, f)]))
        rest = [b for b in rest if not within(b, f)]
    words = [w for w in words if not any(f[0] < (w[0] + w[2]) / 2 < f[2] and f[1] < (w[1] + w[3]) / 2 < f[3] for f in boxes)]
    edge = scanner_edge(rest, ink.shape, em)
    page.edge = len(edge)
    page.edge_letters = sum(0.3 * em < b.h < 1.3 * em and 0.1 * em < b.w < 1.3 * em for b in edge)
    rest = [b for b in rest if b not in edge]
    if not rest and not groups:
        return page
    rules = long_rules(rest, em)                # a ruled line across the page is a picture of its own
    rest = [b for b in rest if b not in rules]
    groups += [(None, [b]) for b in rules]
    gutter = find_gutter(rest, em, ink.shape[1]) if not boxes else None
    if gutter:
        x, top = gutter
        parts = [[b for b in rest if b.y0 <= top], [b for b in rest if b.y0 > top and b.x1 < x],
                 [b for b in rest if b.y0 > top and b.x1 >= x]]
        texts = [[w for w in words if w[1] <= top], [w for w in words if w[1] > top and w[2] < x + 0.3 * em],
                 [w for w in words if w[1] > top and w[2] >= x + 0.3 * em]]
    else:
        parts, texts = [rest], [words]
    lines, stray = [], []
    for column, (part, ws) in enumerate(zip(parts, texts)):
        ls, st = column_lines(part, ws, number, em, vocab, ink.shape[0])
        for l in ls:
            l.column = column
        lines += ls
        stray += st
    for box, group in groups:
        if group:
            lines.append(Line(number, box[3], group, [], "figure", frame=box) if box else
                         Line(number, group[0].y1, group, [], "figure"))
    join_rows(lines, em, vocab)
    # whatever is left over goes with the nearest line, so that no ink is lost
    for c in stray:
        text = [l for l in lines if l.kind != "figure"] or lines
        if text:
            dist = {id(l): min((gap(c, d) for d in l.blobs), default=1e9) for l in text}
            near = min(text, key=lambda l: dist[id(l)])
            if max(c.h, c.w) < 0.35 * em and dist[id(near)] > 1.2 * em:
                page.specks.append((c.x0, c.y0))    # dirt, far from any text
                continue
            near.blobs.append(c)
            page.stray += dist[id(near)] > 0.5 * em and not (c.w > 15 * em and c.h < 0.2 * em)       # a ruled line may stand alone
        else:
            lines.append(Line(number, c.y1, [c], [], "figure"))
    lines.sort(key=lambda l: (l.column, l.frame[1] if l.frame else l.box()[1] if l.kind == "figure" else l.base - 0.7 * em))
    seen = set()
    for _ in range(50):
        found = next((r for r in scripts_run(lines, em) if tuple(sorted(c.id for c in r[0])) not in seen), None)
        if not found:
            break
        run, mine, other = found
        seen.add(tuple(sorted(c.id for c in run)))
        mine.blobs = [c for c in mine.blobs if c not in run]
        other.blobs += run
        page.moved += len(run)
    # a mark hugging another line's ink belongs there (hats on capitals, scripts between close lines)
    for _ in range(200):
        found = [(c, a, z) for c, a, z in suspects(lines, em) if z.kind != "figure" and len(a.blobs) > 1]
        if not found:
            break
        c, mine, other = found[0]
        pair = [c] + [d for l in (mine, other) for d in l.blobs if d is not c and twins(c, d, em)]
        if len(pair) > 1:                       # the bars of an equals sign go where the nearest other ink is
            dist = lambda l: min((gap(p, d) for p in pair for d in l.blobs if d not in pair), default=1e9)
            mine, other = (mine, other) if dist(other) <= dist(mine) else (other, mine)
        if all(p in other.blobs for p in pair) or (c.id, other.base) in seen:
            break
        seen.add((c.id, other.base))
        for p in pair:
            if p in mine.blobs:
                mine.blobs.remove(p)
                other.blobs.append(p)
                page.moved += 1
    for l in lines:                             # the line's own letters have the last word on its baseline
        feet = [(c.y1, 3 if c.h > 0.58 * em else 1) for c in l.blobs
                if 0.36 * em < c.h < 0.78 * em and c.h < 2.3 * c.w and c.w < 1.2 * em]
        if l.kind != "figure" and len(feet) >= 4:
            votes = {f: sum(w for g, w in feet if abs(g - f) < 0.05 * em) for f, _ in feet}
            foot = max(votes, key=votes.get)
            near = [g for g, _ in feet if abs(g - foot) < 0.05 * em]
            if votes[foot] > 0.4 * sum(w for _, w in feet):
                l.base = int(np.median(near))
    page.suspects = [(c.x0, c.y0) for c, _, _ in suspects(lines, em)]
    standing = lambda l: [d for d in l.blobs if abs(d.y1 - l.base) < 0.1 * em and d.h > 0.36 * em]
    page.misfits = [(l, c.y0) for l in lines if l.kind != "figure" for c in l.blobs if off_line(c, l.base, l.blobs, em)
                    and not any(gap(c, d) < 0.25 * em and d.y0 < c.y1 and c.y0 < d.y1 for d in standing(l))]    # scripts
    text = [c for l in lines if l.kind != "figure" for c in l.blobs]
    home = {c.id: l for l in lines for c in l.blobs}
    page.halves = [(home[bar.id], bar.y0) for bar, _, parts in fractions(text, sorted({l.base for l in lines}), em) for c in parts
                   if home[c.id] is not home[bar.id]]
    for l in lines:
        if l.frame:
            l.image = f"{number:04d}_{l.frame[1]:05d}_{l.frame[0]:04d}.jpg"
            figures.cut(pdf, number, l.frame, DPI, angle, Path(work) / l.image)
            continue
        x0, y0, x1, y1 = l.box()
        mask = np.isin(lab[y0:y1, x0:x1], [c.id for c in l.blobs])
        l.image = f"{number:04d}_{l.base:05d}_{x0:04d}.tif"
        if mask.shape[0] < 32 or mask.shape[1] < 32:            # PDF pages cannot be smaller than 3 points
            mask = np.pad(mask, ((max(0, 32 - mask.shape[0]), 0), (0, max(0, 32 - mask.shape[1]))))
        Image.fromarray(~mask).convert("1").save(Path(work) / l.image, compression="group4", dpi=(DPI, DPI))
        l.segments = join(l, segments(l, em), em)
        l.texts = [text_at(l, s) for s in l.segments]
    page.lines = lines
    return page


def segments(line, em, gap=0.145):
    """x-intervals of ink separated by at least a word gap."""
    out = []
    for a, b in sorted((c.x0, c.x1) for c in line.blobs):
        if out and a - out[-1][1] <= gap * em:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b])
    return out


def join(line, segs, em):
    """Undo cuts inside numbers, and before a period or comma."""
    out = []
    dot = lambda cs: all(c.h < 0.36 * em and c.w < 0.2 * em and line.base - 0.2 * em < c.y0 for c in cs)
    inside = lambda s: [c for c in line.blobs if c.x0 >= s[0] and c.x1 <= s[1]]
    for n, s in enumerate(segs):
        if out:
            a, gap = out[-1], (s[0] - out[-1][1]) / em
            over = [w for w in line.words if w[0] < a[1] - 0.12 * em and w[2] > s[0] + 0.12 * em]
            number = [any(ch.isdigit() for ch in text_at(line, x)) for x in (a, s)]
            cs = inside(s)
            lone = cs and dot(cs) and not dot([max(inside(a), key=lambda c: c.x1)]) and \
                not (n + 1 < len(segs) and dot(inside(segs[n + 1])))
            if gap < 0.3 and any(re.search(r"\d", w[4]) for w in over) or gap < 0.25 and all(number) or lone and gap < 0.32:
                a[1] = s[1]
                continue
        out.append(list(s))
    return out


def text_at(line, seg):
    best = (0, "")
    for w in line.words:
        o = min(seg[1], w[2]) - max(seg[0], w[0])
        if o > best[0]:
            best = (o, w[4])
    return best[1]


def is_word(t, vocab):
    t = t.strip(".,;:()[]“”\"'’!?")
    return bool(t) and (t.lower() in vocab or t in ("a", "A", "I") or (len(t) >= 4 and t.isalpha()))


def vocabulary(pdf, first, last):
    """Words the book itself uses, from its text layer."""
    text = subprocess.run(["pdftotext", "-f", str(first), "-l", str(last), str(pdf), "-"],
                          capture_output=True, text=True).stdout
    counts = Counter(w.lower() for w in re.findall(r"[A-Za-z]{2,}", text))
    return {w for w, n in counts.items() if n >= (2 if len(w) > 3 else 6)}


# ---------------------------------------------------------------- paragraphs

def drop_furniture(pages, em):
    tops = Counter(round(p.lines[0].base / (0.24 * em)) for p in pages if p.lines)
    if not tops:
        return
    head = tops.most_common(1)[0][0]
    for p in pages:
        ls = p.lines
        if len(ls) > 1 and abs(ls[0].base / (0.24 * em) - head) <= 1 and ls[1].base - ls[0].base > 1.6 * em:
            p.furniture += len(ls.pop(0).blobs)
        if len(ls) > 1 and len(ls[-1].blobs) <= 8 and ls[-1].x1 - ls[-1].x0 < 2.2 * em and (
                ls[-1].base - ls[-2].base > 1.6 * em or ls[-1].words and all(w[4].isdigit() or numbers.ROMAN.fullmatch(w[4]) for w in ls[-1].words)):
            p.furniture += len(ls.pop().blobs)


def size(line):
    """Height of a line's letters."""
    h = [c.h for c in line.blobs if c.h > 0.3 * max(d.h for d in line.blobs)]
    return float(np.median(h))


def leaders(line, em):
    """The dots that lead to a page number in a table of contents."""
    dots = sorted((c for c in line.blobs if c.h < 0.16 * em and c.w < 0.16 * em and c.y1 > line.base - 0.2 * em), key=lambda c: c.x0)
    dots = [c for c in dots if not any(d.x0 < c.x1 and c.x0 < d.x1 and d.y1 <= c.y0 for d in line.blobs)]   # not of ? and !
    best = run = []
    for c in dots:
        run = run + [c] if run and 0.3 * em < c.x0 - run[-1].x0 < 1.5 * em and not any(
            run[-1].x1 < d.x0 and d.x1 < c.x0 for d in line.blobs) else [c]
        best = max(best, run, key=len)
    return best


def first_item(q, l, em):
    """Does line l start like the item that paragraph q is?"""
    a = q[0]
    return len(l.segments) > 1 and len(a.segments) > 1 and bool(LABEL.match(a.texts[0])) and abs(l.x0 - a.x0) < 0.4 * em \
        and abs(l.segments[1][0] - a.segments[1][0]) < 0.12 * em and l.segments[1][0] - l.segments[0][1] > 0.3 * em


def group(pages, em, vocab):
    """[[lines], ...] in reading order: each a paragraph, a heading, a display or a figure."""
    out, pitch = [], []
    for p, column in [(p, c) for p in pages for c in sorted({l.column for l in p.lines})]:
        mine = [l for l in p.lines if l.column == column]
        ls = [l for l in mine if l.kind != "figure"]
        if ls:
            starts = Counter(round(l.x0 / (0.14 * em)) for l in ls)
            left = min((x for x, n in starts.items() if n >= 3), default=min(starts)) * 0.14 * em
            right = float(np.percentile([l.x1 for l in ls], 80))
            fonts = [l.font for l in ls if l.font]
            body = float(np.median(fonts)) if fonts else 0
            usual = float(np.median([size(l) for l in ls]))
            steps = [(b.base - a.base) / em for a, b in zip(ls, ls[1:]) if 0.85 < (b.base - a.base) / em < 1.5]
            lead = float(np.median(steps)) if steps else 1.2
        prev, top = None, True
        for l in mine:
            if l.kind == "figure":
                out.append([l])
                prev, top = None, False
                continue
            l.left, l.right, l.indent = left, right, (l.x0 - left) / em
            nword = sum(is_word(t, vocab) for t in l.texts) if l.words else len(l.segments)
            short = l.x1 < right - 1.2 * em
            t0 = l.texts[0]
            l.leader = len(l.segments) > 1 and l.x1 > right - 2 * em and (
                l.segments[-1][0] - l.segments[-2][1] > 2.5 * em or len(leaders(l, em)) > 5)
            vgap = (l.base - prev.base) / em if prev else 9
            centered = l.indent > 2.6 and abs((l.x0 - left) - (right - l.x1)) < 1.5 * em
            if body and l.font > 1.25 * body and size(l) > 1.07 * usual and nword >= 1 and l.indent < 14:
                l.kind = "head"
            elif (l.indent > 2.6 and nword < 3) or (not l.words and centered) or (l.indent > 1.9 and nword < 0.4 * len(l.segments) and short and
                                                    l.x1 < right - 0.8 * em) or (nword == 0 and l.indent > 1) \
                    or (l.indent > 0.9 and len(l.segments) > 6 and nword <= 0.12 * len(l.segments)):
                l.kind = "display"
                if prev and prev.kind == "text" and vgap < 1.35 and (
                        any(abs(l.x0 - s[0]) < 0.35 * em for s in prev.segments[1:2] if LABEL.match(prev.texts[0]))
                        or (prev.indent > 0.6 and abs(l.indent - prev.indent) < 0.3)
                        or (l.indent < 2.2 and LABEL.match(prev.texts[0]))):
                    l.kind = "text"             # the last short line of an indented item
            elif prev and prev.kind == "display" and l.indent > 1.5 and vgap < 1.9 and nword <= 1:
                l.kind = "display"
            if l.x1 - left < 3 * em and l.indent < 0.6 and prev and prev.indent > 2 and vgap < 1.05 \
                    and len(l.segments) == 1 and (prev.kind == "display" or NUMBER.match(t0) or not t0):
                prev.kind = "display"
                l.kind, l.tag = "display", True     # the number of the display it stands beside
            elif prev and prev.tag and l.indent > 1.5 and vgap < 1.05:
                l.kind = "display"
            if len(leaders(l, em)) > 5:
                l.kind = "text"
            if l.whole and not l.column:
                l.kind = "display"
            if l.column and l.kind == "display":
                l.kind = "text"
            new = True
            if prev and l.column:               # an index or other list: one entry per unindented line
                new = l.kind != prev.kind or l.indent < 0.6 or l.kind == "head"
            elif prev:
                q = out[-1]
                if l.kind == prev.kind == "display":
                    new = vgap > 4.5
                elif l.kind == prev.kind == "head":
                    new = vgap > 2.6
                elif l.kind == prev.kind == "text":
                    before_short = prev.x1 < right - 1.2 * em
                    twin = first_item(q, l, em)
                    hanging = len(q) > 1 and q[0].indent < 0.8 and q[-1].indent > 0.9
                    item, first = bool(LABEL.match(t0)) or twin, bool(LABEL.match(q[0].texts[0]))
                    inside = not twin and bool(LABEL.match(q[0].texts[0])) and any(
                        abs(l.x0 - s[0]) < 0.3 * em for s in q[0].segments[1:2])
                    hang = l.indent > 0.6 and not twin and (inside or abs(l.indent - prev.indent) < 0.35 or (len(q) == 1 and q[0].indent < 0.8 and first))
                    new = (item and before_short) or vgap > 1.33 * lead or (l.indent > 0.6 and not hang) \
                        or (l.indent < 0.4 and (before_short or hanging)) \
                        or (item and first and (twin or t0[0] in "([") and abs(l.indent - q[0].indent) < 0.35)
                    end = prev.texts[-1]
                    if new and not before_short and vgap < 1.25 * lead and not item and l.indent > 0.6 and prev.words and end \
                            and end[-1] not in ".:?!)" and is_word(end, vocab):
                        new = False             # mid-sentence: a hanging paragraph, not a new one
                    if len(q) == 1 and not item and vgap < 1.25 * lead and 0.9 < l.indent < q[0].indent - 0.4 \
                            and abs((right - prev.x1) / em - l.indent) < 0.9:
                        new = False             # a quotation whose first line is indented further
                    if not new:
                        pitch.append((p.number, l.base, vgap))
            elif top and out and l.kind == "text" and out[-1][-1].kind == "text" and l.indent < 0.4 \
                    and out[-1][-1].page in (p.number, p.number - 1):
                z = out[-1][-1]
                new = z.x1 < z.right - 1.2 * em or bool(LABEL.match(t0)) or bool(figures.CAPTION.match(out[-1][0].texts[0]))    # else the paragraph runs on from the last page
            if out and not new and (len(leaders(l, em)) > 5 or out[-1][-1].leader):
                new = True
            if new:
                out.append([l])
            else:
                out[-1].append(l)
            prev, top = l, False
    common = Counter(round(v, 1) for *_, v in pitch)
    regular = [v for v, n in common.items() if n >= max(2, 0.03 * len(pitch))]
    odd = [(p, y, round(v, 2)) for p, y, v in pitch if not any(abs(v - r) < 0.085 for r in regular)]
    return out, odd


# ---------------------------------------------------------------- output

class Writer:
    def __init__(self, em, scale, linewidth, vocab, pagemark, pictures):
        self.pictures = pictures
        self.em, self.scale, self.linewidth, self.vocab = em, scale, linewidth, vocab
        self.leaders = []
        self.placed, self.hyphens, self.pagemark, self.marked = Counter(), 0, pagemark, set()

    def mark(self, line):
        if line.page in self.marked:
            return ""
        self.marked.add(line.page)
        return self.pagemark(line.page)

    def use(self, line, blobs):
        for c in blobs:
            self.placed[line.page, c.id] += 1

    def piece(self, line, seg, count=True):
        blobs = [c for c in line.blobs if c.x0 >= seg[0] and c.x1 <= seg[1]]
        if count:
            self.use(line, blobs)
        x0, _, _, y1 = line.box()
        lo, hi = min(c.y0 for c in blobs), max(c.y1 for c in blobs)
        k = 72 / DPI
        hi, lo, pad = hi + PAD, lo - PAD, PAD   # a viewer may lose a thin bar at the very edge
        view = f"{(seg[0] - pad - x0) * k:.2f} {(y1 - hi) * k:.2f} {(seg[1] + pad - x0) * k:.2f} {(y1 - lo) * k:.2f}"
        pdf, page = line.image
        width = (seg[1] - seg[0]) * k * self.scale
        macro = r"\wide" if width > self.linewidth else r"\w"
        return macro + "{%d}{%s}{%s}{%.2fbp}" % (page, pdf, view, (line.base - hi) * k * self.scale)

    def picture(self, lines):
        """A display or figure as one picture (one row per line, at their original offsets)."""
        for l in lines:
            self.use(l, l.blobs)
        name, w, h = self.pictures[id(lines[0])]
        k = 72 / DPI * self.scale
        return r"%s\p{%d}\D{%.2f}{%.2f}{%s}" % (self.mark(lines[0]), lines[0].page, w * k, h * k, name)

    def paragraph(self, lines):
        parts = []
        for n, l in enumerate(lines):
            parts.append(self.mark(l) + r"\p{%d}" % l.page)
            known = bool(l.words)
            dots = leaders(l, self.em) if l.leader else []
            if len(dots) > 5:                   # leave out the dots
                self.use(l, [c for c in l.blobs if dots[0].x0 <= c.x0 <= dots[-1].x1])
                ends = dots[0].x0, dots[-1].x1
                parts.append(r"\hfill ".join(
                    self.piece(l, (min(c.x0 for c in cs), max(c.x1 for c in cs))) for cs in (
                        [c for c in l.blobs if c.x0 < ends[0]], [c for c in l.blobs if c.x0 > ends[1]]) if cs))
                self.leaders += dots
                continue
            for i, seg in enumerate(l.segments):
                box, glue = None, ""
                word = not known or is_word(l.texts[i], self.vocab) and not self.bar(l, seg)
                if i + 1 < len(l.segments):
                    gap = (l.segments[i + 1][0] - seg[1]) / self.em
                    after = not known or is_word(l.texts[i + 1], self.vocab) and not self.bar(l, l.segments[i + 1])
                    if gap > 2.5:
                        glue = r"\hfill "
                    elif word and after:
                        glue = r"\s "
                    elif word or after:
                        glue = r"\e "
                    else:
                        glue = (r"\n" if self.tight(l, seg, l.segments[i + 1], gap) else r"\m") + "{%.2fbp}" % (
                            gap * self.em * 72 / DPI * self.scale)
                elif n + 1 < len(lines):
                    nxt = lines[n + 1]
                    box, glue = self.line_end(l, seg, l.texts[i], nxt)
                    if glue is None:
                        follow = is_word(nxt.texts[0], self.vocab) or not nxt.words
                        glue = r"\s " if word and follow else r"\e "
                parts.append((box or self.piece(l, seg)) + glue)
        first = lines[0]
        if first.kind == "head":
            style = r"\H{}"
        elif len(lines) > 1 and LABEL.match(first.texts[0]) and lines[1].indent > first.indent + 0.5:
            style = r"\I{}"
        else:
            style = r"\noindent " if first.indent < 0.5 else ""
        return "{" + style + "%\n".join(x for x in parts if x) + r"\par}"

    def bar(self, line, seg):
        """Is this a vertical bar (which a text layer calls I or l)?"""
        cs = [c for c in line.blobs if c.x0 >= seg[0] and c.x1 <= seg[1]]
        return len(cs) == 1 and cs[0].h > 0.8 * self.em and cs[0].w < 0.12 * self.em

    def tight(self, line, a, b, gap):
        """Must these two pieces of math stay together?"""
        left = max((c for c in line.blobs if c.x0 >= a[0] and c.x1 <= a[1]), key=lambda c: c.x1)
        right = min((c for c in line.blobs if c.x0 >= b[0] and c.x1 <= b[1]), key=lambda c: c.x0)
        thin = lambda c: c.h > 0.8 * self.em and c.w < 0.36 * self.em               # a delimiter
        off = lambda c: c.y1 < line.base - 0.34 * self.em or c.y0 > line.base - 0.12 * self.em     # a script
        return gap < 0.17 or any(thin(c) or off(c) for c in (left, right))

    def line_end(self, line, seg, text, nxt):
        """(box, glue) when the line ends in a hyphen, else (None, None)."""
        blobs = [c for c in line.blobs if c.x0 >= seg[0] and c.x1 <= seg[1]]
        last = max(blobs, key=lambda c: c.x1)
        e = self.em
        if not ((not text or text[-1] in HYPHENS) and len(blobs) > 1 and last.h < 0.14 * e and 0.12 * e < last.w < 0.45 * e
                and line.base - 0.4 * e < last.y0):
            return None, None
        if not text:
            return None, r"\hk "
        joined = re.sub(r"\W", "", text[:-1]) + re.sub(r"\W.*", "", nxt.texts[0])
        if joined.lower() not in self.vocab:
            return None, r"\hk "               # a real hyphen, as in "semi-inner"
        self.hyphens += 1
        body = self.piece(line, [seg[0], max(c.x1 for c in blobs if c is not last)])
        return body, r"\y{%s}" % self.piece(line, [last.x0, last.x1])


def outline(pdf):
    """[(level, title, page)] of the book's own bookmarks."""
    from pdfminer.pdfdocument import PDFDocument
    from pdfminer.pdfpage import PDFPage
    from pdfminer.pdfparser import PDFParser
    from pdfminer.pdftypes import resolve1
    out = []
    try:
        with open(pdf, "rb") as f:
            doc = PDFDocument(PDFParser(f))
            number = {p.pageid: i for i, p in enumerate(PDFPage.create_pages(doc), 1)}
            for level, title, dest, action, _ in doc.get_outlines():
                if dest is None and action is not None:
                    dest = resolve1(resolve1(action).get("D"))
                if isinstance(dest, (bytes, str)) or hasattr(dest, "name"):
                    dest = resolve1(doc.get_dest(dest if isinstance(dest, bytes) else getattr(dest, "name", dest)))
                if isinstance(dest, dict):
                    dest = resolve1(dest.get("D"))
                if dest and hasattr(dest[0], "objid") and dest[0].objid in number:
                    out.append((level, re.sub(r"[^\w\s.,:()'-]", " ", title), number[dest[0].objid]))
    except Exception:
        pass                                    # no usable outline
    return out


def convert(pdf, pages, work, outs, size, log=print):
    """Reflow pages of a scan. outs: [(path, (width, height, margin[, top lines]))]. Returns a report."""
    work = Path(work) / "ink"
    work.mkdir(parents=True, exist_ok=True)
    vocab = vocabulary(pdf, pages[0], pages[-1])
    sample = [estimate_em(label(page_ink(pdf, p)[0])[1]) for p in pages[len(pages) // 3:][:6]]
    sample = [s for s in sample if s]
    if not sample:
        raise RuntimeError("no text found on the sampled pages")
    em = float(np.median(sample))
    pt = em / PT
    scale = size / pt
    log(f"  type size {pt:.1f} pt; text layer {'found' if vocab else 'missing'}")
    with ProcessPoolExecutor(max(1, (os.cpu_count() or 4) - 2)) as pool:
        done = list(pool.map(read_page, [(str(pdf), p, str(work), em, vocab) for p in pages], chunksize=4))
    log(f"  {len(done)} pages cut into {sum(len(p.lines) for p in done)} lines")
    import img2pdf
    layout = img2pdf.get_fixed_dpi_layout_fun((DPI, DPI))
    sources = {id(l): l.image for p in done for l in p.lines}
    for p in done:                              # one PDF per page, a line per PDF page, fax-compressed
        rows = [l for l in p.lines if not l.frame]
        if rows:
            name = f"lines_{p.number:04d}.pdf"
            (work / name).write_bytes(img2pdf.convert([str(work / l.image) for l in rows], layout_fun=layout))
            for i, l in enumerate(rows, 1):
                l.image = (name, i)
    drop_furniture(done, em)
    groups, odd = group(done, em, vocab)
    # displays and figures as single images: rows may overlap
    pictures = {}
    for g in groups:
        if g[0].frame:
            x0, y0, x1, y1 = g[0].frame
            pictures[id(g[0])] = (sources[id(g[0])], x1 - x0, y1 - y0)
        elif g[0].kind in ("display", "figure"):
            boxes = [l.box() for l in g]
            edge = min([b[0] for l, b in zip(g, boxes) if not l.tag], default=0)
            boxes = [(edge - int(em) - (b[2] - b[0]), b[1], edge - int(em), b[3]) if l.tag and edge - b[2] > em else b
                     for l, b in zip(g, boxes)]     # a number is set close to its display
            x0, y0 = min(b[0] for b in boxes), min(b[1] for b in boxes)
            x1, y1 = max(b[2] for b in boxes), max(b[3] for b in boxes)
            x0, y0, x1, y1 = x0 - 2 * PAD, y0 - 2 * PAD, x1 + 2 * PAD, y1 + 2 * PAD
            y1, x1 = max(y1, y0 + 32), max(x1, x0 + 32)
            page = np.zeros((y1 - y0, x1 - x0), bool)
            for l, b in zip(g, boxes):
                page[b[1] - y0:b[3] - y0, b[0] - x0:b[2] - x0] |= \
                    ~np.array(Image.open(work / sources[id(l)]).convert("1"))[-(b[3] - b[1]):, :b[2] - b[0]]
            name = f"picture_{g[0].page:04d}_{g[0].base:05d}_{x0:04d}"
            Image.fromarray(~page).convert("1").save(work / (name + ".tif"), compression="group4", dpi=(DPI, DPI))
            (work / (name + ".pdf")).write_bytes(img2pdf.convert([str(work / (name + ".tif"))], layout_fun=layout))
            pictures[id(g[0])] = (name + ".pdf", x1 - x0, y1 - y0)
    marks, names = outline(pdf), numbers.labels(pdf, pages)
    total, furniture = sum(p.total for p in done), sum(p.furniture for p in done)
    report = {"pages": len(done), "type_size": round(pt, 2), "blobs": total, "furniture": furniture,
              "figures": sum(bool(l.frame) for g in groups for l in g),
              "figure_pages": sorted({l.page for g in groups for l in g if l.frame}),
              "displays": sum(g[0].kind == "display" for g in groups), "odd_lines": odd,
              "stray": [(p.number, p.stray) for p in done if p.stray], "edge": sum(p.edge for p in done),
              "edge_letters": [(p.number, p.edge_letters) for p in done if p.edge_letters],
              "skewed": sum(abs(p.angle) > 0.04 for p in done), "moved": sum(p.moved for p in done),
              "suspects": [(p.number, x, y) for p in done for x, y in p.suspects], "built": [],
              "specks": sum(len(p.specks) for p in done), "halves": sorted({(p.number, y) for p in done for l, y in p.halves if l.kind == "text"}),
              "misfits": [(p.number, y) for p in done for l, y in p.misfits if l.kind == "text"]}
    for out, (w, h, margin, *top) in outs:
        room = numbers.gap(top, size)
        def pagemark(n, seen=set(p.number for p in done)):
            return "".join(r"\B{%d}{%d}{%s}" % (lev - 1, i, t) for i, (lev, t, q) in enumerate(marks) if q == n)
        writer = Writer(em, scale, (w - 2 * margin) * 72, vocab, pagemark, pictures)
        body = [writer.picture(g) if g[0].kind in ("display", "figure") else writer.paragraph(g) for g in groups]
        head = (DATA / "ink.tex").read_text()
        for a, b in (("WIDTH", w), ("HEIGHT", h), ("GEOMETRY", numbers.geometry(margin, room)), ("PREAMBLE", numbers.PREAMBLE), ("SCALE", f"{scale:.4f}"),
                     ("PAD", f"{PAD * 72 / DPI * scale:.3f}bp"),
                     ("LEAD", f"{1.24 * size:.2f}"), ("SIZE", size), ("TITLE", re.sub(r"[^\w\s.,()-]", " ", Path(pdf).stem))):
            head = head.replace(f"@{a}@", str(b))
        tex = work / (re.sub(r"\W", "_", Path(out).parent.name + "_" + Path(out).stem) + ".tex")
        source = head + "\n\n".join(body) + "\n\\end{document}\n"
        made = tex.with_suffix(".pdf")
        made.unlink(missing_ok=True)
        lg = ""
        for _ in range(3):                      # the page numbers come from the log of the first run
            ranges = {int(n): (int(a), int(b)) for n, a, b in re.findall(r"^PAGES (\d+) (\d+) (\d+)", lg, re.M)}
            tex.write_text(source.replace("@TABLES@", numbers.tables(ranges, names) if ranges else ""))
            subprocess.run(["pdflatex", "-interaction=nonstopmode", tex.name], cwd=work,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            lg = tex.with_suffix(".log").read_text(errors="replace")
        if not made.exists():
            raise RuntimeError(f"pdflatex produced no PDF; see {tex.with_suffix('.log')}")
        shutil.move(made, out)
        over = [float(x) for x in re.findall(r"Overfull \\hbox \(([\d.]+)pt too wide", lg)]
        report["built"].append({"file": Path(out).parent.name, "errors": re.findall(r"^! (.*)", lg, re.M),
                                "shrunk": lg.count("SHRUNK"), "hyphens": writer.hyphens,
                                "overfull": [x for x in over if x > margin * 72.27 - 2],
                                "lost": total - furniture - report["specks"] - sum(p.edge for p in done) - len(writer.placed),
                                "rendered": ink_balance(out, groups, sources, work, scale, pictures,
                                                        (w - 2 * margin, h - 2 * margin - numbers.BOTTOM - room)),
                                "repeated": sum(v > 1 for v in writer.placed.values())})
        log(f"wrote {out}")
    return report


def ink_balance(out, groups, sources, work, scale, pictures, room):
    """Ink area printed in the output over ink area it should have; 1 unless something is hidden or cut off."""
    want = 0
    for g in groups:
        shrink = 1
        if id(g[0]) in pictures:
            _, w, h = pictures[id(g[0])]
            shrink = min(1, room[0] * DPI / (w * scale), 0.97 * room[1] * DPI / (h * scale))
        for l in g:
            if l.frame:
                dark = (255 - np.array(Image.open(work / sources[id(l)]).convert("L"), float)).sum() / 255
                want += dark * (DPI / figures.PRINT_DPI) ** 2 * shrink ** 2
            else:
                want += int((~np.array(Image.open(work / sources[id(l)]).convert("1"))).sum()) * shrink ** 2
    got, dpi = 0.0, 300
    n = int(re.search(r"Pages:\s+(\d+)", subprocess.run(["pdfinfo", str(out)], capture_output=True, text=True).stdout)[1])
    for p in range(1, n + 1):
        raw = subprocess.run(["pdftoppm", "-r", str(dpi), "-gray", "-f", str(p), "-l", str(p), str(out)],
                             capture_output=True, check=True).stdout
        picture = np.array(Image.open(BytesIO(raw)).convert("L"), float)
        picture = picture[:-int(0.125 * dpi)]       # without the page number
        got += (255 - picture).sum() / 255
    return got * (DPI / dpi) ** 2 / (want * scale ** 2)


def problems(report):
    out = {"irregularly spaced lines to inspect": len(report["odd_lines"]),
           "marks that may belong to another line": len(report["suspects"]),
           "letters off their line": len(report["misfits"]),
           "fractions split between lines": len(report["halves"]),
           "pages with stray marks": len(report["stray"]),
           "letter-sized marks removed at the page edge": sum(n for _, n in report["edge_letters"])}
    for b in report["built"]:
        for key, name in (("lost", "ink blobs lost"), ("repeated", "ink blobs repeated")):
            out[f"{b['file']}: {name}"] = b[key]
        out[f"{b['file']}: ink printed differs from the scan by %"] = round(100 * abs(b["rendered"] - 1), 2) if abs(b["rendered"] - 1.01) > 0.03 else 0
        out[f"{b['file']}: lines past the page edge"] = len(b["overfull"])
        out[f"{b['file']}: TeX errors"] = len(b["errors"])
    return {k: v for k, v in out.items() if v}


def write_report(report, path, pdf):
    bad = problems(report)
    lines = [f"# reflow --ink report: {Path(pdf).name}", "",
             f"- {report['pages']} pages, type size {report['type_size']} pt, {report['displays']} displays, {report['figures']} figures",
             f"- ink blobs: {report['blobs']}, of which headers and page numbers: {report['furniture']}, marks at the page edge: {report['edge']}, "
             f"specks far from any text: {report['specks']}",
             f"- pages straightened: {report['skewed']}; marks moved to a nearer line: {report['moved']}"]
    for b in report["built"]:
        lines.append(f"- {b['file']}: {b['shrunk']} displays or figures shrunk, {b['hyphens']} line-end hyphens dropped, "
                     f"ink printed / ink in the scan: {b['rendered']:.4f}")
    if report["figure_pages"]:
        lines.append(f"- pages with figures, kept as pictures: {', '.join(map(str, report['figure_pages']))}")
    lines += ["", "## Problems", ""] + ([f"- {k}: **{v}**" for k, v in bad.items()] or ["none"])
    where = lambda items: [f"- p. {p}, {y / DPI:.2f} in from the top" + (f" (spacing {v} em)" if v else "") for p, y, v in items]
    if report["odd_lines"]:
        lines += ["", "## Irregularly spaced lines", ""] + where(report["odd_lines"])
    if report["misfits"]:
        lines += ["", "## Letters off their line", ""] + where([(p, y, None) for p, y in report["misfits"]])
    if report["halves"]:
        lines += ["", "## Fractions split between lines", ""] + where([(p, y, None) for p, y in report["halves"]])
    if report["suspects"]:
        lines += ["", "## Marks that may belong to another line", ""] + where([(p, y, None) for p, x, y in report["suspects"]])
    if report["edge_letters"]:
        lines += ["", "## Letter-sized marks removed at the page edge", ""] + [f"- p. {p}: {n}" for p, n in report["edge_letters"]]
    if report["stray"]:
        lines += ["", "## Stray marks", ""] + [f"- p. {p}: {n}" for p, n in report["stray"]]
    path.write_text("\n".join(lines) + "\n")
    return bad
