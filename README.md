# textbook-reflow

Reformats PDF files with LaTeX for different sized screens (i.e. ereaders).

The text is re-typeset at a readable size, and every formula is checked against the original PDF. Formulas that fail the check are replaced by a vector crop of the original.

## Install

Requires Python 3.10+, a TeX distribution, [pandoc](https://pandoc.org), [poppler](https://poppler.freedesktop.org) and [llama.cpp](https://github.com/ggml-org/llama.cpp). On a Mac:

```bash
brew install pandoc poppler llama.cpp
python3 -m venv .venv
.venv/bin/pip install -e .
```

The first run downloads the OCR model.

## Usage

```bash
.venv/bin/reflow book.pdf --device move
```

| Option | Meaning | Default |
|---|---|---|
| `--device NAME` | `paperwhite`, `move`, or `WxH` in inches; may be repeated | `paperwhite` |
| `--pages 30-55,149` | PDF pages to convert, counting from 1 | all |
| `--size 10` | body text in points (10, 11 or 12) | 10 |
| `--out DIR` | where the PDFs go | current folder |
| `--work DIR` | where intermediate files go | `<out>/<book>.reflow` |
| `--chunk 20` | pages per OCR chunk | 20 |
| `--dpi 192` | OCR resolution | 192 |
| `--force` | run on a book whose fonts cannot be checked | off |

Expect roughly 20 s per page on an M3 Max, nearly all of it OCR. Finished chunks are kept, so an interrupted run resumes when the same command is repeated, and adding a device needs no new OCR. Try a few pages first with `--pages`.

Each run writes `report.md` in the work folder. It lists the cropped formulas, anything unresolved, and any text that is missing from or added to the output. The exit code is 1 if a formula is unresolved or a chunk failed or aligned poorly. Read the report before trusting the result.

## Pipeline

1. **OCR** (`ocr.py`): [Marker](https://github.com/datalab-to/marker)'s vision model turns page images into Markdown with LaTeX math.
2. **Check** (`glyphs.py`, `check.py`): the LaTeX is recompiled, and its stream of glyphs and rules is aligned with the one stored in the book's PDF. TeX writes boxes in a fixed order, so a correct formula gives the same stream. A formula is flagged if its symbols, scripts, rule widths, dots or matrix columns differ, or if it does not compile.
3. **Repair** (`repair.py`): each flagged formula is replaced by a vector crop of the book's page.
4. **Build** (`build.py`): pandoc and LuaLaTeX typeset the result at the device's screen size. Displays wider than the screen are shrunk to fit.

## Limitations

- The check needs a PDF made by TeX with Computer Modern and AMS Type 1 fonts. Scans do not work, and neither do books set in other math fonts.
- The check does not compare spacing, or bold and italic prose.
- Figures are included as the images Marker extracts; they have not been tested.
- OCR artifacts in prose are reported but not repaired.

## Tests

```bash
.venv/bin/pip install -e '.[test]'
.venv/bin/pytest
```

The tests use a small made-up document and need TeX, pandoc and poppler, but no OCR. Book content is kept out of this repository by `.gitignore`.
