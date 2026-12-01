"""Compare OCR'd formulas with the book: recompile them, align glyph streams, report differences."""
import json
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path

from rapidfuzz.distance import Indel

from . import glyphs
from .ocr import formulas

DATA = Path(__file__).with_name("data")
BAD = r"\S"         # stands in for a formula that does not compile


@dataclass
class Result:
    flags: dict                                     # formula number -> list of reasons
    spans: dict                                     # formula number -> indices into book
    book: list                                      # canonical book stream
    bad: set = field(default_factory=set)           # formulas that do not compile
    diffs: list = field(default_factory=list)       # (page, book text, OCR text) outside formulas
    pairs: list = field(default_factory=list)       # (book page, output page) of every aligned token
    matched: float = 0.0                            # fraction of the book's tokens that align


def balanced(t):
    depth = 0
    for m in re.finditer(r"\\.|[{}]", t, re.S):
        depth += {"{": 1, "}": -1}.get(m[0], 0)
        if depth < 0:
            return False
    return depth == 0 and len(re.findall(r"\\left(?![a-zA-Z])", t)) == len(re.findall(r"\\right(?![a-zA-Z])", t)) \
        and "$" not in t.replace(r"\$", "")


def compile_check(ast, work, name):
    """Compile the OCR text with every formula tagged. Formulas that break TeX are stubbed out."""
    nodes = formulas(ast)
    original = [m["c"][1] for m in nodes]
    bad = {n for n, t in enumerate(original, 1) if not balanced(t)}
    tex, pdf, log = (work / f"{name}.{x}" for x in ("tex", "pdf", "log"))
    try:
        for _ in range(8):
            for n in bad:
                nodes[n - 1]["c"][1] = BAD
            body = subprocess.run(["pandoc", "-f", "json", "-t", "latex", "-L", str(DATA / "mark.lua")],
                                  input=json.dumps(ast), capture_output=True, text=True, check=True).stdout
            body = re.sub(r"\\(?:sub)*(?:section|paragraph)\{", r"\\par\\textbf{", body)
            body = re.sub(r"\\label\{[^}]*\}", "", body)
            tex.write_text((DATA / "check.tex").read_text() + body + "\n\\end{document}\n")
            pdf.unlink(missing_ok=True)
            subprocess.run(["pdflatex", "-interaction=nonstopmode", tex.name], cwd=work,
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            new, current = set(), None
            for line in log.read_text(errors="replace").splitlines():
                if m := re.match(r"MKBEGIN (\d+)", line):
                    current = int(m[1])
                elif line.startswith("MKEND"):
                    current = None
                elif line.startswith("!") and current and current not in bad:
                    new.add(current)
            if not new:
                break
            bad |= new
        if not pdf.exists():
            raise RuntimeError(f"the check document did not compile; see {log}")
        return pdf, bad
    finally:
        for n, t in enumerate(original, 1):
            nodes[n - 1]["c"][1] = t


def _text(toks):
    return "".join(glyphs.DIGITS.get(t.rstrip("^_"), t if len(t) == 1 else
                                     {"period": ".", "comma": ","}.get(t, " ")) for t, _ in toks)


def geometry(pairs, k, matrix):
    """Differences in layout that the token order cannot show. pairs: [(book Tok, ocr Tok)]."""
    why = []
    # three dots: horizontal, vertical or diagonal
    for (b1, o1), (b2, o2) in zip(pairs, pairs[1:]):
        if b1.name == b2.name == "period" and b1.page == b2.page:
            db = ((b2.x0 - b1.x0) * k, (b2.y0 - b1.y0) * k)
            do = (o2.x0 - o1.x0, o2.y0 - o1.y0)
            if max(map(abs, db)) < 9 and max(map(abs, do)) < 9 and max(abs(db[0] - do[0]), abs(db[1] - do[1])) > 1.5:
                why.append("dots run in a different direction")
                break
    if not matrix:
        return why
    # matrix columns: two entries aligned vertically in one version must not sit in different
    # columns of the other (this is how a misplaced blank cell shows)
    big = [(b, o) for b, o in pairs if b.kind == "g" and b.size * k > 8.5 and not b.font.startswith("CMEX")]
    for i, (b1, o1) in enumerate(big):
        for b2, o2 in big[i + 1:]:
            if b1.page != b2.page or abs(b1.y0 - b2.y0) * k < 6 or abs(o1.y0 - o2.y0) < 6:
                continue
            db, do = (b2.x0 + b2.x1 - b1.x0 - b1.x1) * k / 2, (o2.x0 + o2.x1 - o1.x0 - o1.x1) / 2
            if (abs(db) < 2 and abs(do) > 10) or (abs(do) < 2 and abs(db) > 10) or (db * do < 0 and min(abs(db), abs(do)) > 4):
                why.append(f"column positions differ ({b1.name}, {b2.name})")
                return why
    return why


def compare(book, ocr, body=10.0, matrices=()):
    """Align two canonical streams; ocr tokens carry formula tags."""
    ids = {}
    enc = [[ids.setdefault(t, len(ids)) for t, _ in s] for s in (book, ocr)]
    flags, spans, pairs, diffs, equal, match = {}, {}, {}, [], 0, {}
    k = 10.0 / body

    def flag(n, why):
        flags.setdefault(n, []).append(why)

    for op in Indel.opcodes(*enc):
        i, j, a, b = op.src_start, op.src_end, op.dest_start, op.dest_end
        if op.tag == "equal":
            equal += j - i
            for d in range(j - i):
                match[a + d] = i + d
                tb, to = book[i + d][1], ocr[a + d][1]
                n = to.tag
                if not n:
                    continue
                spans.setdefault(n, []).append(i + d)
                pairs.setdefault(n, []).append((tb, to))
                if tb.kind == "r":
                    wb, wo = (tb.x1 - tb.x0) * k, to.x1 - to.x0
                    if abs(wb - wo) > max(1.2, 0.1 * wb):
                        flag(n, f"rule width {wb:.1f} vs {wo:.1f} pt")
                elif len(tb.name) == 1 and glyphs.is_bold(tb) != glyphs.is_bold(to):
                    flag(n, f"bold differs on {tb.name}")
            continue
        tags = {t.tag for _, t in ocr[a:b] if t.tag}
        if not tags and i < j:
            # glyphs missing from the OCR belong to the formula on either side
            left = ocr[a - 1][1].tag if a else None
            right = ocr[a][1].tag if a < len(ocr) else None
            near = {left} if left == right else {left, right}
            if left != right and j - i > 40:
                near = set()                # a lost paragraph, not a lost symbol
            tags = {n for n in near if n}
        if tags:
            why = f"book [{' '.join(t for t, _ in book[i:j])[:80]}] ocr [{' '.join(t for t, _ in ocr[a:b])[:80]}]"
            for n in tags:
                spans.setdefault(n, []).extend(range(i, j))
                flag(n, why)
        elif {t for t, _ in book[i:j] + ocr[a:b]} == {"R"}:
            continue                        # ruling in tables and the like
        elif not _line_break(book, ocr, i, j, a, b):
            page = book[min(i, len(book) - 1)][1].page if book else 0
            diffs.append([page, i, j, _text(book[i:j]), _text(ocr[a:b])])
    extent = {}
    for at, (_, t) in enumerate(ocr):
        if t.tag:
            extent.setdefault(t.tag, [at, at])[1] = at
    for n, ps in pairs.items():
        for why in geometry(ps, k, n in matrices):
            flag(n, why)
    for n, s in list(spans.items()):
        s.sort()
        if n in flags:
            spans[n] = _bracket(match, extent[n], len(book)) or (_densest(s) if s else [])
        if not spans[n]:
            del spans[n]                        # nothing in the book corresponds to it
    res = Result(flags, spans, book)
    res.diffs = _merge(diffs, book)
    res.pairs = [(book[i][1].page, ocr[a][1].page) for a, i in match.items()]
    res.matched = equal / max(1, len(book))
    return res


def _densest(s):
    """The main cluster of a formula's matched glyphs, without stray matches far away."""
    runs = [[s[0]]]
    for x in s[1:]:
        if x - runs[-1][-1] > 25:
            runs.append([])
        runs[-1].append(x)
    run = max(runs, key=len)
    return list(range(run[0], run[-1] + 1))


def _bracket(match, extent, total, solid=4, reach=40):
    """A formula's place in the book, from where the text on either side of it aligns solidly."""
    first, last = extent

    def anchored(p):
        run = [match.get(p + d) for d in range(solid)]
        return None not in run and run == list(range(run[0], run[0] + solid))

    hi = next((match[p] - (p - last - 1) for p in range(last + 1, last + reach) if anchored(p)), None)
    lo = next((match[p] + (first - p) for p in range(first - 1, first - reach, -1) if p >= solid - 1
               and anchored(p - solid + 1)), None)
    if hi is None and not any(p > last for p in match):
        hi = total
    if lo is None and not any(p < first for p in match):
        lo = 0
    # a whole lost paragraph next to the formula does not belong to it
    if lo is None or hi is None or not 0 < hi - lo <= 3 * (last - first + 1) + 100:
        return None
    return list(range(lo, hi))


def _line_break(book, ocr, i, j, a, b):
    """True if the only difference is a hyphen at the end of one of the book's or output's lines."""
    part = [t for t, _ in book[i:j]] + [t for t, _ in ocr[a:b]]
    if part != ["hyphen"]:
        return False
    stream, at = (ocr, a) if i < j else (book, i)           # the version without the hyphen
    if not 0 < at < len(stream):
        return False
    left, right = stream[at - 1][1], stream[at][1]
    return left.page != right.page or right.x0 < left.x0


def _merge(diffs, book, gap=3):
    """Join differences a few glyphs apart, showing the text between them."""
    out = []
    for page, i, j, b, o in diffs:
        if out and i - out[-1][2] <= gap:
            between = _text(book[out[-1][2]:i])
            out[-1][2:] = [j, out[-1][3] + between + b, out[-1][4] + between + o]
        else:
            out.append([page, i, j, b, o])
    return [(p, f"{_text(book[max(0, i - 25):i])}[{b}]{_text(book[j:j + 15])}", o) for p, i, j, b, o in out]


def expected(book, cropped):
    """The book's stream as the finished PDF should show it: crops as single tokens.

    cropped: list of (token indices replaced, indices of an equation number to keep after the crop).
    """
    skip, put = set(), {}
    for body, number in cropped:
        skip |= set(body) | set(number)
        put[min(body)] = number
    out = []
    for i, (t, tok) in enumerate(book):
        if i in put:
            if not (out and out[-1][0] == "CROP"):
                out.append(("CROP", tok._replace(name="CROP", kind="c")))
            out += [book[n] for n in put[i]]
        if i not in skip:
            out.append((t, tok))
    return out


def final(expected_chunks, pdf, body=10.0):
    """Compare the finished PDF with the book. Returns (differences per chunk, glyphs off the page,
    {output page: first and last page of the book on it})."""
    from pdfminer.pdfpage import PDFPage
    toks = glyphs.read(pdf, crops=True)
    with open(pdf, "rb") as f:
        w, h = next(PDFPage.get_pages(f)).mediabox[2:]
    off = [(t.page, t.name) for t in toks
           if t.kind == "g" and (t.x0 < 0 or t.x1 > w or t.y0 < 0 or t.y0 + 0.5 * t.size > h)]
    parts, current = {}, None
    for t in toks:
        if t.kind == "m":
            current = int(t.name[5:])
        elif current is not None:
            parts.setdefault(current, []).append(t)
    plain = lambda s: [(t.rstrip("^_"), k._replace(tag=None)) for t, k in s]       # levels were checked before
    out, pages = {}, {}
    for n, exp in expected_chunks.items():
        res = compare(plain(exp), plain(glyphs.canon(parts.get(n, []), body)))
        out[n] = res.diffs
        for b, o in res.pairs:
            a, z = pages.get(o, (b, b))
            pages[o] = min(a, b), max(z, b)
    return out, off, pages


def run(pdf, pages, ast, work, name="check"):
    toks = glyphs.read(pdf, set(pages))
    body = glyphs.body_size(toks)
    book = glyphs.canon(glyphs.drop_furniture(toks, body), body)
    out, bad = compile_check(ast, work, name)
    matrices = {n for n, m in enumerate(formulas(ast), 1)
                if re.search(r"matrix\}|\{array\}|\{cases\}", m["c"][1])}
    res = compare(book, glyphs.canon(glyphs.read(out)), body, matrices)
    res.bad, res.body, res.raw = bad, body, toks
    for n in bad:
        res.flags.setdefault(n, []).insert(0, "does not compile")
    for n, _ in enumerate(formulas(ast), 1):
        if n not in res.spans and n not in res.flags:
            res.flags[n] = ["not found in the book"]
    return res
