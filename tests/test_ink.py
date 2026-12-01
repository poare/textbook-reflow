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
    assert report["built"][0]["lost"] == 0 and abs(report["built"][0]["rendered"] - 1) < 0.045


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


def line_of(n, base, count, x=400):
    return [ink.Blob(n + k, x + 45 * k, base - 40, x + 45 * k + 35, base) for k in range(count)]


def test_last_short_row_far_from_every_line():
    em = 83
    text = [b for i, y in enumerate((1000, 1100, 1200)) for b in line_of(100 * i, y, 50)]
    row = [ink.Blob(901, 1500, 1418, 1552, 1424), ink.Blob(902, 1500, 1432, 1552, 1438), ink.Blob(903, 1580, 1394, 1615, 1450)]
    lines, stray = ink.column_lines(text + row, [], 1, em, set(), 4000)
    assert stray == [] and lines[-1].base == 1450 and sorted(b.id for b in lines[-1].blobs) == [901, 902, 903]


def test_fraction_stays_together():
    em = 83
    text = line_of(0, 1000, 20) + line_of(100, 1000, 20, 1500) + [b for i, y in enumerate((1200, 1300)) for b in line_of(200 + 100 * i, y, 50)]
    fraction = [ink.Blob(901, 1380, 976, 1430, 982), ink.Blob(902, 1390, 900, 1420, 956), ink.Blob(903, 1385, 1000, 1425, 1040)]
    lines, _ = ink.column_lines(text + fraction, [], 1, em, set(), 4000)
    assert {901, 902, 903} <= {b.id for b in lines[0].blobs}


def test_lower_limit_belongs_to_the_integral():
    em = 83
    integral = ink.Blob(900, 1320, 900, 1350, 1030)
    limit = [ink.Blob(901, 1356, 1020, 1380, 1026), ink.Blob(902, 1400, 1008, 1430, 1036)]
    upper = ink.Line(1, 1000, line_of(0, 1000, 20) + [integral])
    lower = ink.Line(1, 1100, line_of(100, 1100, 50) + limit)
    assert [(sorted(c.id for c in run), z) for run, _, z in ink.scripts_run([upper, lower], em)] == [([901, 902], upper)]


def test_equation_number_between_two_rows_is_split_off():
    em = 83
    rows = line_of(0, 1000, 15, 1500)
    number = [ink.Blob(901, 400, 1000 - 108, 440, 1000 - 48), ink.Blob(902, 450, 1000 - 108, 490, 1000 - 48)]
    parts = ink.split(ink.Line(1, 1000, rows + number), em)
    assert sorted(len(p.blobs) for p in parts) == [2, 15]
    assert len(ink.split(ink.Line(1, 1000, rows + line_of(901, 1000, 2)), em)) == 1


def test_inclusion_is_not_a_fraction():
    em = 83
    bar, cup, below = ink.Blob(1, 400, 1000, 455, 1006), ink.Blob(2, 400, 955, 455, 992), ink.Blob(3, 405, 1030, 445, 1070)
    assert ink.fractions([bar, cup, below], [1010], em) == []


def test_page_numbers_and_periods_stay_attached():
    em = 83
    one, eight, dot = ink.Blob(1, 400, 944, 425, 1000), ink.Blob(2, 443, 944, 480, 1000), ink.Blob(3, 500, 990, 510, 1000)
    line = ink.Line(1, 1000, [one, eight, dot], [(400, 940, 425, 1000, "1"), (443, 940, 480, 1000, "8")])
    assert ink.join(line, ink.segments(line, em), em) == [[400, 510]]


def test_contents_line_is_set_without_its_dots():
    em = 83
    dots = [ink.Blob(50 + k, 900 + 50 * k, 992, 908 + 50 * k, 1000) for k in range(20)]
    line = ink.Line(1, 1000, line_of(0, 1000, 8) + dots + [ink.Blob(90, 2000, 944, 2037, 1000)])
    assert ink.leaders(line, em) == dots
    assert ink.leaders(ink.Line(1, 1000, line_of(0, 1000, 8)), em) == []


def test_rows_of_a_formula_are_one_line():
    em = 83
    top, bottom = ink.Line(1, 960, line_of(0, 960, 4)), ink.Line(1, 985, line_of(50, 1005, 6))
    far = ink.Line(1, 1100, line_of(100, 1100, 20))
    lines = [top, bottom, far]
    ink.join_rows(lines, em, set())
    assert far in lines and len(lines) == 3             # they do not overlap enough
    top.blobs.append(ink.Blob(99, 600, 940, 640, 1000))
    ink.join_rows(lines, em, set())
    assert len(lines) == 2 and lines[0].whole and len(lines[0].blobs) == 11


def test_long_rule_is_separate_but_not_a_fraction_bar():
    em = 83
    rule, bar = ink.Blob(1, 400, 800, 3000, 806), ink.Blob(2, 400, 2000, 1800, 2006)
    assert ink.long_rules([rule, bar, *line_of(10, 1990, 20)], em) == [rule]


def test_equals_signs_correct_the_baseline():
    em = 83
    row = [ink.Blob(k, 400 + 60 * k, 944, 440 + 60 * k, 1000) for k in range(3)]
    equals = [ink.Blob(10, 700, 968, 755, 974), ink.Blob(11, 700, 984, 755, 990)]
    assert ink.by_equals([966], row + equals, em) == [1000]
    assert ink.by_equals([1000], row + equals, em) == [1000]
