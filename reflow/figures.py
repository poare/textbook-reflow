"""Find the figures on a scanned page, and cut them out in gray or color."""
import re
import subprocess
from io import BytesIO

import numpy as np
from PIL import Image
from scipy import ndimage

CAPTION = re.compile(r"(figure|fig\.?|table|plate|diagram)$", re.I)
PRINT_DPI = 300                 # no sharper than the screens


def embedded(pdf, page, dpi):
    """Boxes (in pixels) of the gray and color images inside a page; not the page's own background."""
    from pdfminer.converter import PDFLayoutAnalyzer
    from pdfminer.layout import LTImage
    from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
    from pdfminer.pdfpage import PDFPage
    out = []

    class Images(PDFLayoutAnalyzer):
        def receive_layout(self, ltpage):
            self.page = ltpage

    device = Images(PDFResourceManager(), laparams=None)
    try:
        with open(pdf, "rb") as f:
            for p in PDFPage.get_pages(f, pagenos={page - 1}):
                PDFPageInterpreter(device.rsrcmgr, device).process_page(p)
    except Exception:
        return []
    k, h = dpi / 72, device.page.y1

    def walk(x):
        if isinstance(x, LTImage):
            wide, high = x.width > 0.9 * device.page.width, x.height > 0.9 * device.page.height
            if (x.bits or 1) > 1 and not (wide and high):
                out.append((int(x.x0 * k), int((h - x.y1) * k), int(x.x1 * k), int((h - x.y0) * k)))
        elif hasattr(x, "__iter__"):
            for y in x:
                walk(y)

    walk(device.page)
    return out


def halftones(gray, em):
    """Boxes of the areas that are neither paper nor ink."""
    n = max(4, int(0.5 * em))
    h, w = (s // n * n for s in gray.shape)
    mid = ((gray[:h, :w] > 50) & (gray[:h, :w] < 205)).reshape(h // n, n, w // n, n).mean((1, 3)) > 0.5
    lab, _ = ndimage.label(mid)
    return [(s[1].start * n, s[0].start * n, s[1].stop * n, s[0].stop * n) for s in ndimage.find_objects(lab)
            if s[0].stop - s[0].start >= 5 and s[1].stop - s[1].start >= 5]


def text_rows(words, em, vocab):
    """Vertical extents of the lines of running text and captions."""
    rows = []
    for w in sorted(words, key=lambda w: w[1] + w[3]):
        if rows and abs((w[1] + w[3]) - (rows[-1][-1][1] + rows[-1][-1][3])) < 0.8 * em:
            rows[-1].append(w)
        else:
            rows.append([w])
    out = []
    for r in rows:
        r.sort()
        known = [w for w in r if w[4].strip(".,;:()").lower() in vocab and len(w[4]) > 1]
        if CAPTION.match(r[0][4]) or len(known) >= 4 and known[-1][2] - known[0][0] > 8 * em:
            out.append((min(w[1] for w in known or r), max(w[3] for w in known or r), r[0][0], r[-1][2]))
    return out


def find(gray, blobs, words, em, vocab, boxes):
    """Boxes of the figures on a page. boxes: images inside the PDF's page."""
    h, w = gray.shape
    if (gray < 200).mean() > 0.35:
        return [(0, 0, w, h)]                   # a cover
    seeds = [b for b in boxes if b[3] - b[1] > 1.7 * em and b[2] - b[0] > 1.7 * em] + halftones(gray, em)
    seeds += [(b.x0, b.y0, b.x1, b.y1) for b in blobs if b.w > 4 * em and b.h > 3 * em and 0.12 < b.w / b.h < 12]
    rows = text_rows(words, em, vocab)
    for a, b, x0, x1 in rows:                   # something right above a figure's caption
        row = " ".join(w[4] for w in sorted(words) if a < (w[1] + w[3]) / 2 < b)
        if re.match(r"fig\w*\.? *\d[\d.]* ?[:.]", row, re.I):
            above = [c for c in blobs if a - 2.5 * em < c.y1 <= a and not any(r[0] < (c.y0 + c.y1) / 2 < r[1] for r in rows)]
            if above:
                c = max(above, key=lambda c: c.y1)
                seeds.append((c.x0, c.y0, c.x1, c.y1))
    if not seeds:
        return []
    rows = [r for r in rows
            if not any(s[1] < (r[0] + r[1]) / 2 < s[3] and min(s[2], r[3]) - max(s[0], r[2]) > 0.3 * (r[3] - r[2]) for s in seeds)]
    n = 4                                       # faint lines count too: the darkest of every 4 x 4 pixels
    small = gray[:h // n * n, :w // n * n].reshape(h // n, n, w // n, n).min((1, 3))
    lab, _ = ndimage.label(small < 190, structure=np.ones((3, 3)))
    marks = []
    for s in ndimage.find_objects(lab):
        x0, y0, x1, y1 = s[1].start * n, s[0].start * n, s[1].stop * n, s[0].stop * n
        in_text = any(a - 0.1 * em < (y0 + y1) / 2 < b + 0.1 * em for a, b, *_ in rows) and y1 - y0 < 2 * em
        if not in_text and max(x1 - x0, y1 - y0) > 2 * n and not (x1 - x0 > 20 * em and y1 - y0 < 0.4 * em):
            marks.append((x0, y0, x1, y1))
    out = []
    for s in sorted(seeds, key=lambda s: -(s[2] - s[0]) * (s[3] - s[1])):
        if any(s[0] >= r[0] and s[1] >= r[1] and s[2] <= r[2] and s[3] <= r[3] for r in out):
            continue
        # bounds: the nearest lines of text above and below
        top = max([r[1] for r in rows if (r[0] + r[1]) / 2 < (s[1] + s[3]) / 2], default=0)
        bottom = min([r[0] for r in rows if (r[0] + r[1]) / 2 > (s[1] + s[3]) / 2], default=h)
        box, rest, grew = list(s), [m for m in marks if (m[1] + m[3]) / 2 > top and (m[1] + m[3]) / 2 < bottom], True
        while grew:
            grew = False
            for m in list(rest):
                gap = 0.6 * em if m[0] < box[2] + em and m[2] > box[0] - em else 0
                if m[1] < box[3] + gap and m[3] > box[1] - gap:
                    rest.remove(m)
                    new = [min(box[0], m[0]), min(box[1], m[1]), max(box[2], m[2]), max(box[3], m[3])]
                    grew, box = grew or new != box, new
        pad = int(0.08 * em)
        out.append((max(0, box[0] - pad), max(0, box[1] - pad), min(w, box[2] + pad), min(h, box[3] + pad)))
    merged = True
    while merged:
        merged = False
        for a in out:
            for b in out:
                if a is not b and a[1] < b[3] and b[1] < a[3]:
                    out = [c for c in out if c is not a and c is not b]
                    out.append((min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3])))
                    merged = True
                    break
            if merged:
                break
    return out


def cut(pdf, page, box, dpi, angle, path):
    """Save one figure as it looks on the page, with a white background; returns its size in pixels of PRINT_DPI."""
    k = PRINT_DPI / dpi
    raw = subprocess.run(["pdftoppm", "-r", str(PRINT_DPI), "-f", str(page), "-l", str(page), str(pdf)],
                         capture_output=True, check=True).stdout
    img = Image.open(BytesIO(raw)).convert("RGB")
    if abs(angle) > 0.04:
        img = img.rotate(angle, Image.BILINEAR, fillcolor=(255, 255, 255))
    img = img.crop([int(v * k) for v in box[:2]] + [int(np.ceil(v * k)) for v in box[2:]])
    a = np.asarray(img, float)
    if (a.max(2) - a.min(2) > 40).mean() < 0.02:
        a = a.mean(2)
    bright = a if a.ndim == 2 else a.mean(2)
    paper = np.percentile(bright[bright > 200], 50) if (bright > 200).mean() > 0.2 else 255
    a = np.clip(a * 255 / min(255, paper - 3), 0, 255).astype(np.uint8)
    Image.fromarray(a).save(path, quality=85, dpi=(PRINT_DPI, PRINT_DPI))
    return a.shape[1], a.shape[0]
