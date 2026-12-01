"""Image reflow of a made-up scan: a LaTeX page turned into a picture, with no text layer."""
import shutil
import subprocess

import numpy as np
import pytest
from PIL import Image

from reflow import build, ink

pytestmark = pytest.mark.skipif(not (shutil.which("pdflatex") and shutil.which("pdftoppm")),
                                reason="needs TeX and poppler")

WORDS = ("every good book has many words on each page so that the program can find the lines and the gaps between "
         "them even when some formula such as $x_{n-1}^2 + \\frac{a}{b} \\leq y^2$ or $\\|f\\|^2$ stands in the middle ")
BODY = r"""
\section*{A Heading}
%s
\[ F(t) = \int_0^{2\pi} \frac{\sum_{j=1}^n a_j}{1 + t^2}\,dt . \]
%s

%s
""" % (WORDS * 2, WORDS * 2, WORDS * 3)


@pytest.fixture(scope="module")
def scan(tmp_path_factory):
    d = tmp_path_factory.mktemp("scan")
    (d / "s.tex").write_text(r"\documentclass{article}\usepackage{amsmath}\begin{document}" + BODY + r"\newpage " + BODY
                             + r"\end{document}")
    subprocess.run(["pdflatex", "-interaction=nonstopmode", "s.tex"], cwd=d, stdout=subprocess.DEVNULL, check=True)
    subprocess.run(["pdftoppm", "-r", "400", "-gray", "s.pdf", "p"], cwd=d, check=True)
    pages = [Image.open(p).convert("L") for p in sorted(d.glob("p-*.pgm"))]
    pages[0].save(d / "scan.pdf", save_all=True, append_images=pages[1:], resolution=400)
    return d / "scan.pdf"


def run(scan, tmp_path, size=10.0, device="move"):
    out = tmp_path / "out.pdf"
    report = ink.convert(scan, [1, 2], tmp_path, [(out, build.DEVICES[device])], size, log=lambda s: None)
    return report, out


def test_every_mark_is_printed_once(scan, tmp_path):
    report, out = run(scan, tmp_path)
    built = report["built"][0]
    assert out.exists() and built["errors"] == [] and built["overfull"] == []
    assert built["lost"] == 0 and built["repeated"] == 0
    assert abs(built["rendered"] - 1) < 0.03
    assert report["displays"] == 2 and report["odd_lines"] == [] and report["suspects"] == []


@pytest.mark.parametrize("size", [8, 14])
def test_type_size(scan, tmp_path, size):
    report, out = run(scan, tmp_path, size)
    assert report["type_size"] == pytest.approx(10, abs=1)        # judged by x-height, which differs between typefaces
    assert report["built"][0]["lost"] == 0 and abs(report["built"][0]["rendered"] - 1) < 0.03


def test_larger_type_takes_more_pages(scan, tmp_path):
    pages = []
    for size in (8, 14):
        (tmp_path / str(size)).mkdir()
        _, out = run(scan, tmp_path / str(size), size)
        info = subprocess.run(["pdfinfo", str(out)], capture_output=True, text=True).stdout
        pages.append(int(info.split("Pages:")[1].split()[0]))
    assert pages[1] > pages[0]


def test_crooked_page_is_straightened():
    page = np.zeros((4800, 3600), bool)
    for y in range(400, 4400, 100):
        page[y:y + 40, 400:3200] = True
    tilted = np.array(Image.fromarray(page).convert("L").rotate(-0.5, Image.BILINEAR)) > 128
    assert ink.skew(tilted) == pytest.approx(0.5, abs=0.15)


def test_script_on_the_wrong_line_is_suspect():
    em = 83
    letter = lambda i, x, base: ink.Blob(i, x, base - 40, x + 35, base)
    upper = ink.Line(1, 500, [letter(i, 100 + 45 * i, 500) for i in range(10)])
    lower = ink.Line(1, 600, [letter(20 + i, 100 + 45 * i, 600) for i in range(10)])
    script = ink.Blob(99, 138, 530, 158, 558)           # just above the lower line's first letter
    lower.blobs.append(script)
    assert ink.suspects([upper, lower], em) == []
    lower.blobs.remove(script)
    upper.blobs.append(script)
    assert ink.suspects([upper, lower], em) == [(script, upper, lower)]


def test_streak_is_not_text():
    streak, letter = ink.Blob(1, 40, 200, 60, 4000), ink.Blob(2, 60, 500, 100, 540)
    assert ink.scanner_edge([streak, letter], (5000, 3600), 83) == [streak]


def test_two_columns_are_found():
    em = 83
    blobs = [ink.Blob(i, x + 45 * k, y, x + 45 * k + 35, y + 40) for i, (x, y, k) in enumerate(
        (x, y, k) for y in range(800, 4800, 100) for x in (400, 2000) for k in range(25))]
    x, top = ink.find_gutter(blobs, em, 3600)
    assert 1525 < x < 2000
    assert ink.find_gutter([ink.Blob(i, x, y, x + 35, y + 40) for i, (x, y) in enumerate(
        (x, y) for y in range(800, 4800, 100) for x in range(400, 3200, 45))], em, 3600) is None


def test_bars_of_an_equals_sign_are_twins():
    bar = lambda i, y: ink.Blob(i, 300, y, 355, y + 6)
    assert ink.twins(bar(1, 560), bar(2, 580), 83)
    assert not ink.twins(bar(1, 560), bar(2, 640), 83)


def test_short_line_gets_its_own_baseline():
    em, n = 83, iter(range(1, 999))
    letter = lambda x, base: ink.Blob(next(n), x, base - 40, x + 35, base)
    digit = lambda x, base: ink.Blob(next(n), x, base - 56, x + 30, base)
    blobs = [letter(400 + 45 * k, y) for y in (1000, 1100, 1200) for k in range(50)]
    last = [digit(400, 1300), digit(460, 1300), digit(520, 1300)]
    lines, stray = ink.column_lines(blobs + last, [], 1, em, set(), 4000)
    assert stray == [] and [l.base for l in lines] == [1000, 1100, 1200, 1300]
    assert lines[-1].blobs == last
    assert not any(ink.off_line(c, l.base, l.blobs, em) for l in lines for c in l.blobs)
    assert ink.off_line(last[0], 1200, lines[2].blobs + last, em)
