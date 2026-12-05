"""The book's own page numbers: find them, and show them in the reflowed PDF."""
import re
import subprocess
from collections import Counter

ROMAN = re.compile(r"(?=[ivxl])(x{0,3}|xl|lx{0,3})(ix|iv|v?i{0,3})", re.I)
BOTTOM, FOOT = 0.05, 0.055      # inches: added to the bottom margin; from the page edge to the foot of the number


def from_roman(s):
    v = [dict(i=1, v=5, x=10, l=50)[c] for c in s.lower()]
    return sum(-a if a < b else a for a, b in zip(v, v[1:] + [0]))


def to_roman(n):
    out = ""
    for value, s in ((50, "l"), (40, "xl"), (10, "x"), (9, "ix"), (5, "v"), (4, "iv"), (1, "i")):
        while n >= value:
            out, n = out + s, n - value
    return out


def candidates(text):
    """(arabic, roman) numbers at either end of the first and last lines of a page."""
    lines = [l.strip() for l in text.split("\n") if l.strip()]
    arabic, roman = set(), set()
    for l in lines[:2] + lines[-2:]:
        ws = l.split()
        ends = [ws[0], ws[-1]]
        for part in (ws, ws[::-1]):             # "1 56" is 156
            run = [w for k, w in enumerate(part[:3]) if all(re.fullmatch(r"\d{1,2}", x) for x in part[:k + 1])]
            ends += ["".join(run[::-1] if part is not ws else run)] if len(run) > 1 else []
        for w in ends:
            if re.fullmatch(r"\d{1,4}", w):
                arabic.add(int(w))
            elif ROMAN.fullmatch(w):
                roman.add(from_roman(w))
    return arabic, roman


def offsets(found, pages, reach=12):
    """{page: PDF page minus printed number}; the offset changes where the PDF lacks blank pages."""
    out = {}
    for p in pages:                             # a page's own number, if the pages nearby confirm it
        votes = Counter(q - n for q in range(p - reach, p + reach + 1) for n in found.get(q, ()))
        own = [p - n for n in found.get(p, ()) if votes[p - n] >= max(4, 0.4 * max(votes.values()))]
        if own:
            out[p] = max(own, key=lambda o: votes[o])
    known = sorted(out)
    for p in pages:                             # an unnumbered page opens a chapter: blank pages come before it
        if p not in out and known:
            before, after = [q for q in known if q < p][-1:], [q for q in known if q > p][:1]
            near = after if after and after[0] - p <= reach else before
            if near and abs(near[0] - p) <= reach:
                out[p] = out[near[0]]
    return out


def printed(texts, stored=None):
    """{PDF page: printed number, as text} from the pages' texts {page: text}; stored: the PDF's own labels."""
    found = {p: candidates(t) for p, t in texts.items()}
    arabic = offsets({p: a for p, (a, r) in found.items()}, texts)
    roman = offsets({p: r for p, (a, r) in found.items()}, texts)
    out = {}
    for p in texts:
        if p in arabic and p - arabic[p] >= 1:
            out[p] = str(p - arabic[p])
        elif p in roman and p - roman[p] >= 1:
            out[p] = to_roman(p - roman[p])
    stored = {p: s for p, s in (stored or {}).items() if s.isdigit() or ROMAN.fullmatch(s)}
    # the labels stored in the PDF are used only if they agree with what is printed (they often do not)
    agree = [stored.get(p) == n for p, n in out.items() if n.isdigit()]
    if not agree or sum(agree) > 0.9 * len(agree):
        out = {**{p: stored[p] for p in texts if p in stored}, **out}
    return out


def labels(pdf, pages):
    """printed() of a book, for the pages being converted."""
    text = subprocess.run(["pdftotext", "-layout", str(pdf), "-"], capture_output=True, text=True).stdout
    stored = {}
    try:
        from pdfminer.pdfdocument import PDFDocument
        from pdfminer.pdfparser import PDFParser
        with open(pdf, "rb") as f:
            for i, l in zip(range(1, 5000), PDFDocument(PDFParser(f)).get_page_labels()):
                stored[i] = l
    except Exception:
        pass                                    # none stored
    names = printed(dict(enumerate(text.split("\f")[:-1], 1)), stored)
    return {p: names[p] for p in pages if p in names}


def span(first, last, names):
    """What to print for the book's pages first to last."""
    a, b = names.get(first, ""), names.get(last, "")
    return a if a == b or not b else b if not a else f"{a}--{b}"


def tables(ranges, names, step=10):
    """TeX for the footers, page labels and bookmarks. ranges: {output page: (first, last) page of the book}."""
    feet = "".join(r"\expandafter\def\csname foot%d\endcsname{%s}" % (n, span(a, b, names)) + "%\n"
                   for n, (a, b) in sorted(ranges.items()))
    # a viewer's "go to page 163" should land where page 163 begins
    marks = " ".join(f"{n - 1}<</P({names.get(b, '')})>>" for n, (a, b) in sorted(ranges.items()))
    out = feet + r"\pdfcatalog{/PageLabels<</Nums[%s]>>}" % (marks if 1 in ranges else "0<</P()>> " + marks) + "%\n"
    begins = {}
    for n, (a, b) in sorted(ranges.items()):
        for p in range(a, b + 1):
            begins.setdefault(p, n)
    tens = [(names[p], n) for p, n in sorted(begins.items()) if names.get(p, "").isdigit() and int(names[p]) % step == 0]
    if tens:
        out += r"\AtEndDocument{\bookmark[level=0,page=%d]{Pages}" % tens[0][1]
        out += "".join(r"\bookmark[level=1,page=%d]{p. %s}" % (n, s) for s, n in tens) + "}%\n"
    return out


# goes into the preamble of every reflowed book; the numbers themselves come from tables()
PREAMBLE = r"""\usepackage{bookmark}\bookmarksetup{open=false}
\makeatletter
\def\@oddfoot{\pdfliteral page{/FOOT BMC}\hfil\normalfont\fontsize{6.5}{7}\selectfont
  \csname foot\the\c@page\endcsname\pdfliteral page{EMC}}
\let\@evenfoot\@oddfoot
\makeatother
"""


def gap(top, size):
    """Inches taken by `top` lines of text at this type size (top: [] or [lines], as a device gives it)."""
    return (top[0] if top else 0) * 1.22 * size / 72.27


def geometry(margin, gap=0.0):
    return f"margin={margin}in,top={margin + gap:.3f}in,bottom={margin + BOTTOM:.3f}in,footskip={margin + BOTTOM - FOOT:.3f}in,headsep=0pt,headheight=0pt"
