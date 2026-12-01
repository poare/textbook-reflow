import numpy as np

from reflow import figures, ink

EM = 83
WORDS = [(400 + 300 * k, y - 60, 600 + 300 * k, y, w) for y in (600, 1600, 1700) for k, w in enumerate(("these", "are", "words", "here", "for", "now"))]
VOCAB = {w[4] for w in WORDS}


def page():
    g = np.full((2000, 2400), 255, np.uint8)
    for x0, y0, x1, y1, _ in WORDS:
        g[y0:y1, x0:x1:3] = 0
    return g


def find(g, words=WORDS, boxes=()):
    return figures.find(g, ink.label(g < 128)[1], words, EM, VOCAB, list(boxes))


def test_text_is_not_a_figure():
    assert find(page()) == []


def test_photograph_is_found():
    g = page()
    g[800:1300, 700:1500] = 120
    (x0, y0, x1, y1), = find(g)
    assert 680 < x0 <= 700 and 780 < y0 <= 800 and 1500 <= x1 < 1540 and 1300 <= y1 < 1340


def test_faint_lines_around_an_embedded_picture_belong_to_it():
    g = page()
    g[900:1100, 900:1100] = 100
    g[1000:1004, 1120:1600] = 170                       # a thin gray line
    g[960:1000, 1640:1670] = 0                          # its label
    (x0, y0, x1, y1), = find(g, boxes=[(900, 900, 1100, 1100)])
    assert x1 >= 1670 and 560 < y0 and y1 < 1540


def test_caption_reveals_a_faint_figure():
    g = page()
    g[900:906, 700:1500] = 170
    g[906:1300, 1100:1104] = 170
    g[1310:1360, 1090:1120] = 0
    words = WORDS + [(800, 1420, 980, 1480, "FIGURE"), (1000, 1420, 1050, 1480, "20"), (1060, 1420, 1070, 1480, ":")]
    (x0, y0, x1, y1), = find(g, words)
    assert y0 <= 900 and y1 >= 1360 and x0 <= 700 and x1 >= 1500 and y1 < 1420
