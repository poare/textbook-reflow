"""End-to-end check on a small made-up document: no book content and no OCR needed."""
import shutil
import subprocess

import pytest

from reflow import build, check, ocr
from reflow.repair import Cropper

pytestmark = pytest.mark.skipif(not (shutil.which("pdflatex") and shutil.which("pandoc")),
                                reason="needs TeX and pandoc")

# (is it a display?, LaTeX)
FORMULAS = [
    (True, r"H = \begin{bmatrix} \alpha & 0 & \overline{w} \\ 0 & \beta & a_1 \\ w & \overline{a_1} & 1 \end{bmatrix}"),
    (True, r"\det F(w) = \frac{d_1 d_2}{d_3} \left( 1 - \frac{|w - w_0|^2 d_3^2}{d_1 d_2} \right)"),
    (False, r"x_{n-1} \in \mathbb{C}^n"),
    (True, r"\sum_{j=1}^{n-1} t_j \overline{u_{j-1}} \leq \rho + \nu_n"),
    (False, r"\omega(t) \not\equiv 0"),
    (True, r"v_k = \langle \underbrace{0, \dots, 1}_k, 0, \dots, 0 \rangle"),
    (False, r"B^* \Omega_n^{-1} B"),
    (True, r"A = \begin{bmatrix} \lambda & k_1 & \dots & k_{n-1} \\ 0 & \lambda & & \vdots \\ \vdots & & \ddots & k_1 \\ "
           r"0 & \dots & 0 & \lambda \end{bmatrix}"),
    (True, r"p_n(t) = \overline{\omega_{n-1}} t + \cdots + \overline{\omega_0} t^n"),
]
PROSE = "These words separate one formula from the next so that the two streams have something to align on"


def text(fs, wrap):
    return "\n\n".join(f"{PROSE} number {'abcdefghi'[i]} {wrap(d, t)} and the sentence continues after it."
                       for i, (d, t) in enumerate(fs))


def markdown(fs):
    return text(fs, lambda d, t: f"\n\n$${t}$$\n\n" if d else f"${t}$")


@pytest.fixture(scope="module")
def book(tmp_path_factory):
    d = tmp_path_factory.mktemp("book")
    body = text(FORMULAS, lambda d, t: rf"\[{t}\]" if d else f"${t}$")
    (d / "b.tex").write_text(r"\documentclass{article}\usepackage{amsmath,amssymb}\begin{document}"
                             + body + r"\end{document}")
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "b.tex"], cwd=d,
                   stdout=subprocess.DEVNULL, check=True)
    return d / "b.pdf"


def run(book, fs, tmp_path):
    ast = ocr.to_ast(markdown(fs))
    return ast, check.run(book, [1, 2], ast, tmp_path)


def test_correct_transcription_is_not_flagged(book, tmp_path):
    _, res = run(book, FORMULAS, tmp_path)
    assert res.flags == {} and res.diffs == []


@pytest.mark.parametrize("n, old, new", [
    (1, r"\overline{a_1}", r"\frac{1}{a_1}"),
    (1, r"\overline{w}", "w"),
    (1, r"& 0 & \overline", r"& \overline"),
    (2, "d_3^2", "d_3"),
    (2, "1 - ", "1 + "),
    (3, r"\mathbb{C}", "C"),
    (3, "n-1", "n+1"),
    (4, r"\leq", "<"),
    (4, "t_j", "t_k"),
    (4, "n-1", "n"),
    (4, r"\nu", "v"),
    (5, r"\not\equiv", r"\neq"),
    (6, r"\underbrace{0, \dots, 1}_k, 0, \dots, 0", r"\underbrace{0, \dots, 1, 0, \dots, 0}_k"),
    (7, r"B^* \Omega_n^{-1} B", r"B \Omega_n^{-1} B^*"),
    (7, "B^*", "B_*"),
    (8, r"0 & \lambda & & \vdots", r"0 & \lambda & \vdots &"),
    (8, r"\vdots & & \ddots & k_1", r"\vdots & \ddots & & k_1"),
    (8, r"\ddots", r"\vdots"),
    (8, r"\ddots", r"\dots"),
    (9, r"\overline{\omega_0} t^n", r"\overline{\omega_0 t^n}"),
])
def test_wrong_formula_is_flagged(book, tmp_path, n, old, new):
    fs = list(FORMULAS)
    d, t = fs[n - 1]
    assert old in t
    fs[n - 1] = (d, t.replace(old, new, 1))
    _, res = run(book, fs, tmp_path)
    assert set(res.flags) == {n}


@pytest.mark.parametrize("broken", [r"\frac{1}{", r"\nosuchmacro x", r"\left( x", r"a^b^c"])
def test_formula_that_breaks_tex_is_isolated(book, tmp_path, broken):
    fs = list(FORMULAS)
    fs[3] = (True, broken)
    _, res = run(book, fs, tmp_path)
    assert res.bad == {4} and set(res.flags) == {4} and res.spans[4]


def test_lost_text_is_reported(book, tmp_path):
    md = markdown(FORMULAS).replace(PROSE + " number c ", "", 1)
    res = check.run(book, [1, 2], ocr.to_ast(md), tmp_path)
    assert res.diffs


def test_lost_short_word_is_reported(book, tmp_path):
    md = markdown(FORMULAS).replace("so that the two", "that the two", 1)
    res = check.run(book, [1, 2], ocr.to_ast(md), tmp_path)
    assert len(res.diffs) == 1


def finish(book, fs, tmp_path, tamper=None):
    """Check, repair, build and compare the finished PDF with the book, as cli.process and cli.main do."""
    ast, res = run(book, fs, tmp_path)
    nodes = ocr.formulas(ast)
    cropper = Cropper(book, tmp_path, res.body, raw=res.raw)
    cropped, doubtful = [], []
    for n in res.flags:
        node, idx = nodes[n - 1], list(range(res.spans[n][0], res.spans[n][-1] + 1))
        node["c"][1] = cropper.crop(node["c"][1], node["c"][0]["t"] == "DisplayMath", [res.book[i][1] for i in idx])
        assert "includegraphics" in node["c"][1]
        doubtful += cropper.problems
        cropped.append((idx, []))
    if tamper:
        tamper(ast)
    out = tmp_path / "out.pdf"
    b = build.build(build.mark_chunks([(0, ast)]), tmp_path, book, out, build.DEVICES["move"], 10, "test")
    diffs, off, _ = check.final({0: check.expected(res.book, cropped)}, out)
    return b, doubtful, diffs[0], off


def test_finished_pdf_matches_book(book, tmp_path):
    fs = list(FORMULAS)
    fs[0] = (True, "wrong")
    fs[2] = (False, "x")
    fs[7] = (True, r"\frac{1}{")
    b, doubtful, diffs, off = finish(book, fs, tmp_path)
    assert b["errors"] == [] and doubtful == [] and diffs == [] and off == []


@pytest.mark.parametrize("tamper", [
    lambda ast: ast["blocks"].pop(3),
    lambda ast: ocr.formulas(ast)[3]["c"].__setitem__(1, "x"),
    lambda ast: ocr.formulas(ast)[0]["c"].__setitem__(1, "x"),          # a crop lost
])
def test_change_after_the_check_is_reported(book, tmp_path, tamper):
    fs = list(FORMULAS)
    fs[0] = (True, "wrong")
    assert finish(book, fs, tmp_path, tamper)[2]


def test_bad_crop_is_reported(book, tmp_path):
    _, res = run(book, FORMULAS, tmp_path)
    cropper = Cropper(book, tmp_path, res.body, raw=res.raw)
    toks = [res.book[i][1] for i in res.spans[2]]
    cropper.crop("", True, toks)
    assert cropper.problems == []
    page, (x0, y0, x1, y1) = toks[0].page, cropper._box(toks, False)
    assert cropper._verify(page, (x0 + 15, y0, x1, y1), toks)           # clips a glyph
    assert cropper._verify(page, (x0, y0, x1, y1 + 30), toks)           # takes in the line above


def test_unreadable_book_is_refused(tmp_path):
    (tmp_path / "t.tex").write_text(r"\documentclass{article}\usepackage{mathptmx}\begin{document}Times only.\end{document}")
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "t.tex"], cwd=tmp_path, stdout=subprocess.DEVNULL, check=True)
    from reflow import glyphs
    assert glyphs.tex_fraction(glyphs.read(tmp_path / "t.pdf")) == 0


def test_list_labels_are_kept():
    text = "1. 8. First.\n2. 9. Second.\n\n1. (a) One.\n- (b) Two.\n\n5. Plain.\n6. Plain too.\n\n7. (a) Part.\n"
    plain = subprocess.run(["pandoc", "-f", ocr.PANDOC_FROM, "-t", "plain"], input=ocr.clean(text),
                           capture_output=True, text=True).stdout
    assert plain.split() == "8. First. 9. Second. (a) One. (b) Two. 5. Plain. 6. Plain too. 7. (a) Part.".split()
