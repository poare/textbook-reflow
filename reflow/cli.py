"""reflow book.pdf --device move"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import build, check, glyphs, ocr
from .repair import Cropper


def parse_pages(s, total):
    if not s:
        return list(range(1, total + 1))
    pages = []
    for part in s.split(","):
        a, _, b = part.partition("-")
        pages += range(int(a), int(b or a) + 1)
    bad = [p for p in pages if not 1 <= p <= total]
    if bad:
        raise SystemExit(f"pages {bad} are outside 1-{total}")
    return sorted(set(pages))


def chunks(pages, size):
    """Runs of consecutive pages, at most `size` long, on fixed boundaries so that reruns reuse them."""
    out = []
    for p in pages:
        if out and p == out[-1][-1] + 1 and len(out[-1]) < size:
            out[-1].append(p)
        else:
            out.append([p])
    return out


def page_count(pdf):
    info = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True, check=True).stdout
    return int(re.search(r"Pages:\s+(\d+)", info)[1])


def process(pdf, chunk, work, args, log):
    """OCR, check and repair one chunk; returns (repaired AST, report)."""
    name = f"{chunk[0]:04d}-{chunk[-1]:04d}"
    ast = ocr.to_ast(ocr.run_chunk(pdf, chunk, work, args.dpi, log).read_text())
    nodes = ocr.formulas(ast)
    rep = {"pages": [chunk[0], chunk[-1]], "formulas": len(nodes), "cropped": [], "unresolved": [],
           "missing": [], "extra": [], "matched": 0.0}
    res = check.run(pdf, chunk, ast, work, f"check_{name}")
    rep["matched"], rep["missing"], rep["extra"] = round(res.matched, 4), res.missing, res.extra
    cropper = Cropper(pdf, work, res.body, args.size)
    for n in sorted(res.flags):
        node = nodes[n - 1]
        source, display = node["c"][1], node["c"][0]["t"] == "DisplayMath"
        toks = [res.book[i][1] for i in range(res.spans[n][0], res.spans[n][-1] + 1)] if n in res.spans else []
        new = cropper.crop(source, display, toks)
        entry = {"formula": n, "page": toks[0].page if toks else None, "why": res.flags[n][:4], "source": source}
        if new:
            node["c"][1] = new
            rep["cropped"].append(entry)
        else:
            if n in res.bad:
                node["c"][1] = r"\text{[formula not recovered]}"
            rep["unresolved"].append(entry)
    return ast, rep


def write_report(reports, built, path, pdf):
    total = {k: sum(len(r[k]) for r in reports) for k in ("cropped", "unresolved", "missing", "extra")}
    nform = sum(r["formulas"] for r in reports)
    lines = [f"# reflow report: {Path(pdf).name}", "",
             f"- formulas: {nform}", f"- flagged and replaced by a crop of the book: {total['cropped']}",
             f"- flagged but **unresolved** (OCR version kept): {total['unresolved']}",
             f"- passages of book text missing from the output: {total['missing']}",
             f"- passages of output text not in the book: {total['extra']}", ""]
    for out, b in built:
        lines.append(f"- {out}: {b['errors']} TeX errors, {b['shrunk']} displays shrunk (smallest {b['smallest']:.2f}x)"
                     + (f", missing characters {' '.join(b['missing_glyphs'])}" if b["missing_glyphs"] else ""))
    low = [r for r in reports if r["matched"] < 0.9]
    if low:
        lines += ["", "**Poorly aligned chunks (the check is unreliable there):** "
                  + ", ".join(f"pp. {r['pages'][0]}-{r['pages'][1]} ({r['matched']:.0%})" for r in low)]
    for title, key in (("Unresolved formulas", "unresolved"), ("Cropped formulas", "cropped")):
        lines += ["", f"## {title}", ""]
        for r in reports:
            for e in r[key]:
                where = e["page"] or f"{r['pages'][0]}-{r['pages'][1]}"
                lines.append(f"- p. {where}: `{e['source'][:90]}` ({'; '.join(e['why'])[:200]})")
    for title, key in (("Text missing from the output", "missing"), ("Text not in the book", "extra")):
        lines += ["", f"## {title}", ""]
        for r in reports:
            lines += [f"- p. {p}: {t[:150]}" for p, t in r[key]]
    path.write_text("\n".join(lines) + "\n")
    return nform, total, low


def main(argv=None):
    ap = argparse.ArgumentParser(prog="reflow", description="Re-typeset a TeX-made PDF for a small screen.")
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--device", action="append", metavar="NAME",
                    help=f"{', '.join(build.DEVICES)}, or WxH in inches; repeatable (default: paperwhite)")
    ap.add_argument("--pages", help="1-based PDF pages, e.g. 30-55,149 (default: all)")
    ap.add_argument("--size", type=int, default=10, choices=(10, 11, 12), help="body text in points (default 10)")
    ap.add_argument("--out", type=Path, default=Path("."), help="output folder (default: current)")
    ap.add_argument("--work", type=Path, help="work folder (default: <out>/<book>.reflow)")
    ap.add_argument("--dpi", type=int, default=192, help="OCR resolution (default 192)")
    ap.add_argument("--chunk", type=int, default=20, help="pages per OCR chunk (default 20)")
    ap.add_argument("--force", action="store_true", help="run even if the book's fonts cannot be checked")
    args = ap.parse_args(argv)
    log = lambda s: print(s, flush=True)

    pdf = args.pdf.resolve()
    if not pdf.exists():
        raise SystemExit(f"no such file: {pdf}")
    missing = ocr.check_tools() + [t for t in ("pandoc", "pdflatex", "lualatex", "pdftoppm", "pdfinfo")
                                   if not shutil.which(t)]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    devices = [build.parse_device(d) for d in (args.device or ["paperwhite"])]
    pages = parse_pages(args.pages, page_count(pdf))
    work = (args.work or args.out / f"{pdf.stem}.reflow").resolve()
    (work / "ocr").mkdir(parents=True, exist_ok=True)
    args.out.mkdir(parents=True, exist_ok=True)

    sample = pages[len(pages) // 4:][:10]
    frac = glyphs.tex_fraction(glyphs.read(pdf, set(sample)))
    log(f"{pdf.name}: {len(pages)} pages, {frac:.0%} of sampled glyphs in Computer Modern/AMS fonts")
    if frac < 0.9 and not args.force:
        raise SystemExit("This book's fonts cannot be checked reliably (--force to run anyway).")

    whole, reports = None, []
    for chunk in chunks(pages, args.chunk):
        try:
            ast, rep = process(pdf, chunk, work, args, log)
        except Exception as e:
            log(f"  pages {chunk[0]}-{chunk[-1]} FAILED: {e}")
            rep = {"pages": [chunk[0], chunk[-1]], "formulas": 0, "cropped": [], "unresolved": [], "extra": [],
                   "missing": [(chunk[0], f"pages {chunk[0]}-{chunk[-1]} failed: {e}")], "matched": 0.0}
            reports.append(rep)
            continue
        reports.append(rep)
        log(f"  pages {chunk[0]}-{chunk[-1]}: {rep['formulas']} formulas, {len(rep['cropped'])} cropped, "
            f"{len(rep['unresolved'])} unresolved, {rep['matched']:.1%} aligned")
        if whole is None:
            whole = ast
        else:
            whole["blocks"] += ast["blocks"]
    if whole is None:
        raise SystemExit("nothing was converted")

    built = []
    for name, dims in devices:
        out = args.out.resolve() / f"{pdf.stem}_{name}.pdf"
        built.append((out.name, build.build(whole, work, pdf, out, dims, args.size, pdf.stem)))
        log(f"wrote {out}")
    report = work / "report.md"
    (work / "report.json").write_text(json.dumps(reports, indent=1))
    nform, total, low = write_report(reports, built, report, pdf)
    log(f"{nform} formulas: {total['cropped']} cropped, {total['unresolved']} unresolved; "
        f"missing text {total['missing']}, extra text {total['extra']}; "
        f"TeX errors {sum(b['errors'] for _, b in built)}. Report: {report}")
    return 0 if not (total["unresolved"] or low) else 1


if __name__ == "__main__":
    sys.exit(main())
