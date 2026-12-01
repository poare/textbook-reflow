"""Read a TeX-made PDF as a stream of glyphs and rules, in content-stream order.

TeX writes a page's boxes in a fixed order (numerator, rule, denominator; rule, then the
contents of an overline; matrices row by row), so two PDFs of the same formula give the
same stream whatever the page layout. canon() turns that stream into comparable tokens.
"""
import re
from collections import Counter, namedtuple

from pdfminer.pdfdevice import PDFTextDevice
from pdfminer.pdfinterp import PDFPageInterpreter, PDFResourceManager
from pdfminer.pdfpage import PDFPage
from pdfminer.pdftypes import resolve1
from pdfminer.utils import apply_matrix_pt

# kind 'g' (glyph) or 'r' (rule); (x0, y0)-(x1, y1) is the baseline extent, or the rule's box
Tok = namedtuple("Tok", "kind name font size x0 y0 x1 y1 page tag")

# fonts whose glyph names this module understands
TEX_FONT = re.compile(r"(CM|MSAM|MSBM|EUFM|EUSM|EUEX|EURM|RSFS|LASY|SF|LM|EC)[A-Z]*\d")
MATH_FONT = re.compile(r"(CMMI|CMSY|CMEX|CMBSY|CMMIB|MSAM|MSBM|EUFM|EUSM|RSFS)")


def _glyph_names(spec):
    """code -> glyph name, from the embedded Type 1 program and the Encoding entry."""
    names = {}
    descriptor = resolve1(spec.get("FontDescriptor")) or {}
    program = resolve1(descriptor.get("FontFile"))
    if program is not None:
        for m in re.finditer(rb"dup\s+(\d+)\s*/(\S+)\s+put", program.get_data()[:20000]):
            names[int(m[1])] = m[2].decode("latin1")
    encoding = resolve1(spec.get("Encoding"))
    if isinstance(encoding, dict):
        code = 0
        for x in resolve1(encoding.get("Differences", [])):
            if isinstance(x, int):
                code = x
            else:
                names[code] = getattr(x, "name", str(x))
                code += 1
    return names


class _Resources(PDFResourceManager):
    def get_font(self, objid, spec):
        font = super().get_font(objid, spec)
        if not hasattr(font, "gnames"):
            font.gnames = _glyph_names(spec)
        return font


class _Device(PDFTextDevice):
    def __init__(self, resources, crops=False):
        super().__init__(resources)
        self.out, self.page, self.tag = [], 0, None
        self.crops = crops              # True: report an included page as one token, without its contents
        self.depth = 0
        self.foot = False               # inside the page number added by numbers.py

    def set_ctm(self, ctm):
        self.ctm = ctm

    # \mk in the check document tags formula n as /Fn BMC ... EMC
    def begin_tag(self, tag, props=None):
        name = tag.name if isinstance(tag.name, str) else tag.name.decode("latin1")
        if re.fullmatch(r"F\d+", name):
            self.tag = int(name[1:])
        elif name == "FOOT":
            self.foot = True
        elif re.fullmatch(r"CHUNK\d+", name):
            self.out.append(Tok("m", name, "", 0, 0, 0, 0, 0, self.page, None))

    def end_tag(self):
        self.tag, self.foot = None, False

    def begin_figure(self, name, bbox, matrix):
        self.depth += 1

    def end_figure(self, name):
        self.depth -= 1

    def begin_crop(self, bbox):
        """An included page of the book: one token at the place it lands."""
        x, y = apply_matrix_pt(self.ctm, (0, 0))
        self.out.append(Tok("c", "CROP", "", 0, x, y, x, y, self.page, self.tag))

    # dvips + Distiller draws rules as 1x1 images; pdfTeX draws them as filled paths
    def render_image(self, name, stream):
        self._rule([(0, 0), (1, 1)])

    def paint_path(self, gstate, stroke, fill, evenodd, path):
        pts = [(q[i], q[i + 1]) for q in path for i in range(1, len(q) - 1, 2)]
        if pts:
            self._rule(pts)

    def _rule(self, pts):
        if self.crops and self.depth > 1:
            return
        pts = [apply_matrix_pt(self.ctm, p) for p in pts]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        if max(ys) - min(ys) > 3:       # a figure, not a fraction bar or overline
            return
        self.out.append(Tok("r", "R", "", 0, min(xs), min(ys), max(xs), max(ys), self.page, self.tag))

    def render_char(self, matrix, font, fontsize, scaling, rise, cid, ncs, graphicstate):
        adv = font.char_width(cid) * fontsize * scaling
        if self.crops and self.depth or self.foot:
            return adv
        x0, y0 = apply_matrix_pt(matrix, (0, rise))
        x1, _ = apply_matrix_pt(matrix, (adv, rise))
        name = getattr(font, "gnames", {}).get(cid)
        if name is None:
            name = chr(cid) if chr(cid).isalnum() else f"c{cid}"
        fname = str(font.fontname).split("+")[-1]
        size = fontsize * abs(matrix[3])
        self.out.append(Tok("g", name, fname, size, x0, y0, x1, y0, self.page, self.tag))
        return adv


class _Interpreter(PDFPageInterpreter):
    def do_Do(self, xobjid):
        if self.device.crops:
            xobj = resolve1(self.xobjmap.get(getattr(xobjid, "name", xobjid)))
            if xobj is not None and getattr(xobj.get("Subtype"), "name", "") == "Form":
                self.device.begin_crop(None)
                return
        super().do_Do(xobjid)


def read(path, pages=None, crops=False):
    """Raw tokens of the given 1-based pages (all pages if None)."""
    resources = _Resources()
    device = _Device(resources, crops)
    interpreter = _Interpreter(resources, device)
    with open(path, "rb") as f:
        for i, page in enumerate(PDFPage.get_pages(f), 1):
            if pages is None or i in pages:
                device.page = i
                interpreter.process_page(page)
    return device.out


def body_size(toks):
    """The most common glyph size, to the nearest 0.1 pt."""
    sizes = Counter(round(t.size, 1) for t in toks if t.kind == "g")
    return sizes.most_common(1)[0][0] if sizes else 10.0


def tex_fraction(toks):
    """Fraction of glyphs set in fonts this module understands."""
    g = [t for t in toks if t.kind == "g"]
    return sum(bool(TEX_FONT.match(t.font)) for t in g) / len(g) if g else 0.0


def drop_furniture(toks, body):
    """Remove running heads and page numbers."""
    by_page = {}
    for t in toks:
        if t.kind == "g":
            by_page.setdefault(t.page, []).append(t)
    tops = Counter(round(max(t.y0 for t in g)) for g in by_page.values())
    head = None
    if tops:
        y, n = tops.most_common(1)[0]
        if n >= 0.4 * len(by_page):
            # a running head stands clear of the first line of text
            gaps = []
            for g in by_page.values():
                if round(max(t.y0 for t in g)) == y:
                    below = [t.y0 for t in g if t.y0 < y - 3]
                    if below:
                        gaps.append(y - max(below))
            if gaps and sorted(gaps)[len(gaps) // 2] > 1.35 * body:
                head = y
    foot = {}
    for p, g in by_page.items():
        low = min(t.y0 for t in g)
        line = [t for t in g if t.y0 < low + 1]
        rest = [t.y0 for t in g if t.y0 >= low + 1]
        if len(line) <= 5 and all(t.name in DIGITS for t in line) and rest and min(rest) - low > 1.8 * body:
            foot[p] = low
    return [t for t in toks
            if not (head is not None and t.y0 > head - 2) and not (t.page in foot and t.y0 < foot[t.page] + 1)]


DIGITS = {"zero": "0", "one": "1", "two": "2", "three": "3", "four": "4",
          "five": "5", "six": "6", "seven": "7", "eight": "8", "nine": "9"}
_LIGATURES = {"ff", "fi", "fl", "ffi", "ffl"}
_ALIAS = {"tildewide": "tilde", "tildewider": "tilde", "tildewidest": "tilde",
          "hatwide": "circumflex", "hatwider": "circumflex", "hatwidest": "circumflex",
          "vextendsingle": "bar", "quotesingle": "quoteright", "epsilon1": "epsilon",
          "phi1": "varphi", "f_f": "ff", "f_i": "fi", "f_l": "fl", "f_f_i": "ffi", "f_f_l": "ffl"}
# layout rather than meaning: spaces, list bullets, underbrace fill
_IGNORE = {"space", "visiblespace", "bullet", "braceex"}
_HYPHEN = {"hyphen", "sfthyphen", "hyphen.alt", "endash"}
_DELIM = re.compile(r"(bracket|paren|brace|angbracket|floor|ceiling)(left|right)(\w*)$")
_BIGOP = re.compile(r"(summation|integral|contintegral|product|coproduct|union|intersection|logicaland|logicalor|"
                    r"circleplus|circlemultiply|circledot|radical|slash|backslash)")


def canon(toks, body=10.0):
    """[(token, Tok)]: glyph name, with math alphabet and sub/superscript level."""
    k = 10.0 / body
    # a baseline crowded with glyphs of one smaller size is text (a footnote), not scripts
    crowd = Counter((t.page, round(t.y0), round(t.size, 1)) for t in toks if t.kind == "g")
    out, base = [], 0.0
    for idx, t in enumerate(toks):
        if t.kind in "cm":
            if t.kind == "m" or not (out and out[-1][0] == "CROP"):     # a crop may come in several pieces
                out.append((t.name, t))
            continue
        if t.kind == "r":
            if t.x1 - t.x0 > t.y1 - t.y0:
                out.append(("R", t))
            continue
        n = _ALIAS.get(t.name, t.name)
        if n in _IGNORE:
            continue
        if n in _HYPHEN:
            after = next((u for u in toks[idx + 1:idx + 4] if u.kind == "g"), None)
            if after is None or after.page != t.page or after.x0 < t.x0:
                continue                                # end of a line
            out.append(("hyphen", t))
            continue
        delim = _DELIM.match(n)
        ex = t.font.startswith(("CMEX", "EUEX"))
        if ex:
            if n.startswith("bracehtip"):
                n = "hbrace:" + n[9:]
            elif delim:
                if delim[3] in ("ex", "bt", "mid"):     # pieces of one tall delimiter
                    continue
                n = delim[1] + delim[2]
            elif n == "bar" or n.startswith("vextend"):
                if out and out[-1][0].startswith("bar") and abs(out[-1][1].x0 - t.x0) < 0.5:
                    continue
                n = "bar"
            elif n.startswith("radical") and len(n) > 7 and n[7:] in ("vertex", "tp", "bt"):
                if n[7:] != "bt":
                    continue
                n = "radical"
            elif _BIGOP.match(n):
                n = _BIGOP.match(n)[1]
        elif delim:
            n = delim[1] + delim[2]
        if len(n) == 1 and n.isalpha():
            f = t.font
            if f.startswith(("CMSS", "MSBM")):
                n = "BB:" + n
            elif f.startswith(("CMSY", "CMBSY", "EUSM", "RSFS")):
                n = "cal:" + n
            elif f.startswith("EUFM"):
                n = "frak:" + n
        if n == "element" and out and out[-1][0].rstrip("^_") in ("slash", "negationslash") \
                and out[-1][1].page == t.page and t.x0 - 1 / k < out[-1][1].x1 and out[-1][1].x0 < t.x1:
            out.pop()                           # \notin and \not\in overprint different slashes
            n = "notelement"
        lev = ""
        if not ex:
            size = t.size * k
            if size > 8.5 or (size > 7.4 and crowd[t.page, round(t.y0), round(t.size, 1)] >= 12):
                base = t.y0
            else:
                lev = "^" if t.y0 > base + 1 / k else "_"
        for c in (n if n in _LIGATURES else [n]):
            out.append((c + lev, t))
    return out


def is_bold(t):
    return t.font.startswith(("CMBX", "CMB1", "CMMIB", "CMBSY"))
