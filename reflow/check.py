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
    missing: list = field(default_factory=list)     # (page, text): book text absent from the OCR
    extra: list = field(default_factory=list)       # (page, text): OCR text absent from the book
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
    flags, spans, pairs, missing, extra, equal = {}, {}, {}, [], [], 0
    k = 10.0 / body

    def flag(n, why):
        flags.setdefault(n, []).append(why)

    for op in Indel.opcodes(*enc):
        i, j, a, b = op.src_start, op.src_end, op.dest_start, op.dest_end
        if op.tag == "equal":
            equal += j - i
            for d in range(j - i):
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
        elif i < j:
            missing.append((book[i][1].page, i, _text(book[i:j])))
        else:
            page = book[min(i, len(book) - 1)][1].page if book else 0
            extra.append((page, i, _text(ocr[a:b])))
    for n, ps in pairs.items():
        for why in geometry(ps, k, n in matrices):
            flag(n, why)
    for n, s in spans.items():
        s.sort()
        # drop stray matches far from the rest of the formula
        runs = [[s[0]]]
        for x in s[1:]:
            if x - runs[-1][-1] > 25:
                runs.append([])
            runs[-1].append(x)
        spans[n] = max(runs, key=len)
    res = Result(flags, spans, book)
    res.missing, res.extra = _merge(missing), _merge(extra)
    res.matched = equal / max(1, len(book))
    return res


def _merge(items, gap=6):
    """Join neighbouring prose differences and keep those long enough to matter."""
    out = []
    for page, i, text in items:
        if out and i - out[-1][1] <= gap + len(out[-1][2]):
            out[-1][2] += text
        else:
            out.append([page, i, text])
    return [(p, t) for p, _, t in out if len(t.strip()) >= 4]


def run(pdf, pages, ast, work, name="check"):
    toks = glyphs.read(pdf, set(pages))
    body = glyphs.body_size(toks)
    book = glyphs.canon(glyphs.drop_furniture(toks, body), body)
    out, bad = compile_check(ast, work, name)
    matrices = {n for n, m in enumerate(formulas(ast), 1)
                if re.search(r"matrix\}|\{array\}|\{cases\}", m["c"][1])}
    res = compare(book, glyphs.canon(glyphs.read(out)), body, matrices)
    res.bad, res.body = bad, body
    for n in bad:
        res.flags.setdefault(n, []).insert(0, "does not compile")
    for n, _ in enumerate(formulas(ast), 1):
        if n not in res.spans and n not in res.flags:
            res.flags[n] = ["not found in the book"]
    return res
