"""reflow book.pdf --device move"""
import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

from . import build, check, glyphs, ink, numbers, ocr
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
    """OCR, check and repair one chunk; returns (repaired AST, report, expected stream)."""
    name = f"{chunk[0]:04d}-{chunk[-1]:04d}"
    ast = ocr.to_ast(ocr.run_chunk(pdf, chunk, work, args.dpi, log).read_text())
    nodes = ocr.formulas(ast)
    rep = {"pages": [chunk[0], chunk[-1]], "formulas": len(nodes), "cropped": [], "unresolved": [],
           "doubtful": [], "final": {}, "matched": None}
    if args.unchecked:
        # only make sure that it compiles
        _, bad = check.compile_check(ast, work, f"check_{name}")
        for n in bad:
            rep["unresolved"].append({"page": None, "why": ["does not compile"], "source": nodes[n - 1]["c"][1]})
            nodes[n - 1]["c"][1] = r"\text{[formula not recovered]}"
        return ast, rep, None
    res = check.run(pdf, chunk, ast, work, f"check_{name}")
    rep["matched"], rep["body"] = round(res.matched, 4), res.body
    cropper = Cropper(pdf, work, res.body, args.size, res.raw)
    cropped = []
    for n in sorted(res.flags):
        node = nodes[n - 1]
        source, display = node["c"][1], node["c"][0]["t"] == "DisplayMath"
        idx = list(range(res.spans[n][0], res.spans[n][-1] + 1)) if n in res.spans else []
        # raw tokens, so that pieces of tall delimiters and the like count as part of the formula
        toks = [res.book[i][1] for i in idx]
        new = cropper.crop(source, display, toks)
        entry = {"page": toks[0].page if toks else None, "why": res.flags[n][:4], "source": source}
        if new:
            node["c"][1] = new
            rep["cropped"].append(entry)
            if cropper.problems:
                rep["doubtful"].append(dict(entry, why=cropper.problems))
            number = set(map(id, cropper.number))
            cropped.append(([i for i in idx if id(res.book[i][1]) not in number],
                            [i for i in idx if id(res.book[i][1]) in number]))
        else:
            if n in res.bad:
                node["c"][1] = r"\text{[formula not recovered]}"
            rep["unresolved"].append(entry)
    return ast, rep, check.expected(res.book, cropped)


def problems(reports, built):
    """Everything that should stop a reader from trusting the output, as {description: count}."""
    out = {
        "formulas unresolved": sum(len(r["unresolved"]) for r in reports),
        "crops to inspect": sum(len(r["doubtful"]) for r in reports),
        "chunks failed": sum("failed" in r for r in reports),
        "chunks poorly aligned": sum(r["matched"] is not None and r["matched"] < 0.9 for r in reports),
    }
    for name, b in built:
        out[f"{name}: differences from the book"] = sum(len(r["final"].get(name, [])) for r in reports)
        out[f"{name}: glyphs off the page"] = len(b["off_page"])
        out[f"{name}: lines past the page edge"] = len(b["overfull"])
        out[f"{name}: TeX errors"] = len(b["errors"])
        out[f"{name}: missing characters"] = len(b["missing_glyphs"])
    return {k: v for k, v in out.items() if v}


def write_report(reports, built, path, pdf, unchecked):
    bad = problems(reports, built)
    lines = [f"# reflow report: {Path(pdf).name}", ""]
    if unchecked:
        lines += ["**UNCHECKED: no formula or text here has been compared with the book.**", ""]
    lines += [f"- formulas: {sum(r['formulas'] for r in reports)}",
              f"- replaced by a crop of the book: {sum(len(r['cropped']) for r in reports)}"]
    for name, b in built:
        lines.append(f"- {name}: {b['shrunk']} displays shrunk (smallest {b['smallest']:.2f}x)")
    lines += ["", "## Problems", ""] + ([f"- {k}: **{v}**" for k, v in bad.items()] or ["none"])

    def section(title, items):
        if items:
            lines.extend(["", f"## {title}", ""] + items)

    def entries(key):
        return [f"- p. {e['page'] or '%d-%d' % tuple(r['pages'])}: `{e['source'][:90]}` ({'; '.join(e['why'])[:200]})"
                for r in reports for e in r[key]]

    section("Failed chunks", [f"- pp. {r['pages'][0]}-{r['pages'][1]}: {r['failed']}" for r in reports if "failed" in r])
    section("Poorly aligned chunks", [f"- pp. {r['pages'][0]}-{r['pages'][1]}: {r['matched']:.1%}" for r in reports
                                      if r["matched"] is not None and r["matched"] < 0.9])
    section("Unresolved formulas", entries("unresolved"))
    section("Crops to inspect", entries("doubtful"))
    for name, b in built:
        section(f"{name}: differences from the book",
                [f"- p. {p}: book `{x[:160]}` output `{y[:120]}`" for r in reports for p, x, y in r["final"].get(name, [])])
        section(f"{name}: other", [f"- output p. {p}: {g} is off the page" for p, g in b["off_page"][:20]]
                + [f"- line {x:.1f} pt too wide" for x in b["overfull"][:20]]
                + [f"- TeX: {x}" for x in b["errors"][:20]] + [f"- missing character {x}" for x in b["missing_glyphs"]])
    section("Cropped formulas", entries("cropped"))
    path.write_text("\n".join(lines) + "\n")
    return bad


def main(argv=None):
    ap = argparse.ArgumentParser(prog="reflow", description="Reflow a PDF textbook for a small e-reader screen.")
    ap.add_argument("pdf", type=Path)
    ap.add_argument("--device", action="append", metavar="NAME",
                    help=f"{', '.join(build.DEVICES)}, WxH in inches, or WxH@ppi in pixels, e.g. 1404x1872@226; "
                         "repeatable (default: paperwhite). Add your own to DEVICES in reflow/build.py")
    ap.add_argument("--margin", type=float, metavar="IN", help="page margin in inches, for every device")
    ap.add_argument("--top", type=float, metavar="LINES", help="lines to leave empty at the top of each page, "
                    "for a toolbar (default: 2 on the Move, else 0)")
    ap.add_argument("--pages", help="1-based PDF pages, e.g. 30-55,149 (default: all)")
    ap.add_argument("--size", type=float, default=10, help="body text in points (default 10; 8, 9, 10, 11, 12, 14, 17 "
                    "or 20, or any size with --ink)")
    ap.add_argument("--out", type=Path, help="folder for the results, one subfolder per device (default: the book's folder)")
    ap.add_argument("--work", type=Path, help="folder for intermediate files (default: ~/.cache/textbook-reflow/<book>)")
    ap.add_argument("--dpi", type=int, default=192, help="OCR resolution (default 192)")
    ap.add_argument("--chunk", type=int, default=20, help="pages per OCR chunk (default 20)")
    ap.add_argument("--ink", action="store_true", help="rearrange the page images themselves: for scans, no OCR of the math")
    ap.add_argument("--unchecked", action="store_true",
                    help="skip the check, for scans and other books it cannot read")
    args = ap.parse_args(argv)
    log = lambda s: print(s, flush=True)

    pdf = args.pdf.resolve()
    if not pdf.exists():
        raise SystemExit(f"no such file: {pdf}")
    if not args.ink and not args.unchecked:
        sample = parse_pages(args.pages, page_count(pdf))
        sample = sample[len(sample) // 4:][:10]
        frac = glyphs.tex_fraction(glyphs.read(pdf, set(sample)))
        args.ink = frac < 0.9
        log(f"{pdf.name}: {frac:.0%} of sampled glyphs in Computer Modern/AMS fonts: "
            + ("rearranging the page images (--ink)" if args.ink else "re-typesetting with the glyph check"))
    if not args.ink:
        if args.size not in build.SIZES:
            raise SystemExit(f"--size must be one of {', '.join(map(str, build.SIZES))} (any size works with --ink)")
        args.size = int(args.size)
    missing = ([] if args.ink else ocr.check_tools()) + [t for t in ("pdflatex", "pdftoppm", "pdftotext", "pdfinfo") + (() if args.ink else ("pandoc",))
                                   if not shutil.which(t)]
    if missing:
        raise SystemExit("missing: " + ", ".join(missing))
    try:
        devices = [build.parse_device(d, args.margin, args.top) for d in (args.device or ["paperwhite"])]
    except ValueError as e:
        raise SystemExit(str(e))
    pages = parse_pages(args.pages, page_count(pdf))
    args.out = (args.out or pdf.parent).resolve()
    work = (args.work or Path.home() / ".cache" / "textbook-reflow" / pdf.stem).resolve()
    (work / "ocr").mkdir(parents=True, exist_ok=True)
    results = []
    file = f"{pdf.stem} (pp. {args.pages}).pdf" if args.pages else pdf.name     # an extract never replaces the whole book
    for name, dims in devices:
        folder = args.out / build.FOLDERS.get(name, name)
        folder.mkdir(parents=True, exist_ok=True)
        if (folder / file) == pdf:
            raise SystemExit("the result would overwrite the book itself; choose another --out")
        results.append((name, folder / file, dims))

    if args.ink:
        report = ink.convert(pdf, pages, work, [(out, dims) for _, out, dims in results], args.size, log)
        (work / "report.json").write_text(json.dumps(report, indent=1))
        bad = ink.write_report(report, work / "report.md", pdf)
        for k, v in bad.items():
            log(f"  PROBLEM  {k}: {v}")
        log(("" if bad else "No problems found. ") + f"Report: {work / 'report.md'}")
        return 1 if bad else 0

    asts, reports, streams = [], [], {}
    for n, chunk in enumerate(chunks(pages, args.chunk)):
        try:
            ast, rep, stream = process(pdf, chunk, work, args, log)
        except Exception as e:
            log(f"  pages {chunk[0]}-{chunk[-1]} FAILED: {e}")
            reports.append({"pages": [chunk[0], chunk[-1]], "formulas": 0, "cropped": [], "unresolved": [],
                            "doubtful": [], "final": {}, "matched": None, "failed": str(e)})
            continue
        reports.append(rep)
        asts.append((n, ast))
        if stream is not None:
            streams[n] = stream
        log(f"  pages {chunk[0]}-{chunk[-1]}: {rep['formulas']} formulas, {len(rep['cropped'])} cropped, "
            f"{len(rep['unresolved'])} unresolved"
            + (f", {rep['matched']:.1%} aligned" if rep["matched"] is not None else ", UNCHECKED"))
    if not asts:
        raise SystemExit("nothing was converted")
    whole = build.mark_chunks(asts)

    built = []
    for name, out, dims in results:
        b = build.build(whole, work, pdf, out, dims, args.size, pdf.stem)
        b["off_page"] = []
        if streams:
            _, _, ranges = check.final(streams, out, args.size)
            # the page numbers do not change the layout, but check what is really delivered
            b = build.build(whole, work, pdf, out, dims, args.size, pdf.stem, numbers.tables(ranges, numbers.labels(pdf, pages)))
            diffs, b["off_page"], _ = check.final(streams, out, args.size)
            for n, d in diffs.items():
                reports[n]["final"][name] = d
        built.append((name, b))
        log(f"wrote {out}")
    report = work / "report.md"
    (work / "report.json").write_text(json.dumps(reports, indent=1))
    bad = write_report(reports, built, report, pdf, args.unchecked)
    log(f"{sum(r['formulas'] for r in reports)} formulas, {sum(len(r['cropped']) for r in reports)} cropped")
    for k, v in bad.items():
        log(f"  PROBLEM  {k}: {v}")
    log(("UNCHECKED. " if args.unchecked else "" if bad else "No problems found. ") + f"Report: {report}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
