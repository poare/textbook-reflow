# textbook-reflow

Reformats PDF files with LaTeX for different sized screens (i.e. ereaders).

There are two methods, chosen automatically. Each gives one PDF of the whole book per device, at any type size.

- **TeX-made PDFs** are re-typeset, and every formula is checked against the original. Formulas that fail are replaced by a vector crop of the original.
- **Scans** (including many older Springer titles) are reflowed as images: the lines of each page are cut into pieces and set in shorter lines. No symbol is transcribed.

## Install

Requires Python 3.10+, a TeX distribution and [poppler](https://poppler.freedesktop.org). TeX-made PDFs also need [pandoc](https://pandoc.org) and [llama.cpp](https://github.com/ggml-org/llama.cpp). On a Mac:

```bash
brew install pandoc poppler llama.cpp
python3 -m venv .venv
.venv/bin/pip install -e .
```

The first run on a TeX-made PDF downloads the OCR model.

## Usage

```bash
.venv/bin/reflow book.pdf --device move --size 11
```

| Option | Meaning | Default |
|---|---|---|
| `--device NAME` | `paperwhite`, `move`, or `WxH` in inches; may be repeated | `paperwhite` |
| `--pages 30-55,149` | PDF pages to convert, counting from 1 | all |
| `--size 10` | body text in points: 8, 9, 10, 11, 12, 14, 17, 20, or any size for scans | 10 |
| `--out DIR` | where the results go, as `DIR/paperwhite/book.pdf`, `DIR/remarkable-move/book.pdf` | the book's folder |
| `--work DIR` | where intermediate files go | `~/.cache/textbook-reflow/<book>` |
| `--chunk 20` | pages per OCR chunk | 20 |
| `--dpi 192` | OCR resolution | 192 |
| `--ink` | reflow the page images even if the PDF was made by TeX | automatic |
| `--unchecked` | re-typeset without the check, with no protection against OCR errors | off |

TeX-made PDFs take roughly 20 s per page on an M3 Max, nearly all of it OCR; scans take about a second. Finished OCR chunks are kept, so an interrupted run resumes when the same command is repeated, and adding a device needs no new OCR. Try a few pages first with `--pages`.

Each run writes `report.md` in the work folder and exits with code 1 if it lists any problem: formulas that could not be repaired, crops that clip a symbol or show a neighbor, any difference between the finished PDF and the book, text off the page, or TeX errors. For scans it lists marks and fractions that may have been attached to the wrong line, irregularly spaced lines and any ink lost or removed. Read it before trusting the result.

Each page of the result shows the printed page numbers of the book it holds, such as 46–47, in the corner. They are also stored as page labels, so "go to page 46" works in readers that support labels, and as bookmarks every ten pages.

## Pipeline

TeX-made PDFs:

1. **OCR** (`ocr.py`): [Marker](https://github.com/datalab-to/marker)'s vision model turns page images into Markdown with LaTeX math.
2. **Check** (`glyphs.py`, `check.py`): the LaTeX is recompiled, and its stream of glyphs and rules is aligned with the one stored in the book's PDF. TeX writes boxes in a fixed order, so a correct formula gives the same stream. A formula is flagged if its symbols, scripts, rule widths, dots or matrix columns differ, or if it does not compile.
3. **Repair** (`repair.py`): each flagged formula is replaced by a vector crop of the book's page. The crop is checked to hold all of the formula's glyphs and no others.
4. **Build** (`build.py`): pandoc and pdfLaTeX typeset the result at the device's screen size. Displays wider than the screen are shrunk to fit.
5. **Final check** (`check.py`): the finished PDF's glyph stream is compared with the book's.

Scans (`ink.py`):

1. **Read**: each page is straightened, and every blob of ink is assigned to a text line by its position relative to the baselines. Figures (`figures.py`) are cut out whole, in gray or color.
2. **Cut**: lines are cut at word gaps. The searchable text layer, if there is one, tells words from math and finds line-end hyphens. Nothing is printed from it.
3. **Set**: pdfLaTeX breaks the pieces into new lines. Displays and figures wider than the screen are shrunk to fit.
4. **Check**: every blob must be printed exactly once. Small marks that sit closer to another line's ink are listed.

Page numbers (`numbers.py`) are read from the running heads of the book's text layer, where consecutive pages confirm each other. Labels stored in the PDF are used only if they agree, or if there is no text. The book's pages on each page of the result come from the final check's alignment, or for scans from the lines' own pages.

## Limitations

- The glyph check needs a PDF made by TeX with Computer Modern and AMS Type 1 fonts. Digital books in other fonts are treated as scans.
- The check does not compare spacing, or bold and italic prose.
- In TeX-made PDFs, figures are the images Marker extracts; they have not been tested.
- In scans, a mark can be attached to the wrong line. The check lists likely cases, but the symbols around listed spots should be compared with the book.
- Scans without a text layer, with shadows, or with tables come out worse.
- Differences in prose are reported but not repaired.

## Tests

```bash
.venv/bin/pip install -e '.[test]'
.venv/bin/pytest
```

The tests use small made-up documents and need TeX, pandoc and poppler, but no OCR. Book content is kept out of this repository by `.gitignore`.
