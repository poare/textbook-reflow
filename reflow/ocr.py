"""PDF -> Markdown with LaTeX math, by Marker's vision model, in resumable chunks."""
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path


def _marker():
    local = Path(sys.executable).with_name("marker_single")
    return str(local) if local.exists() else shutil.which("marker_single")


def check_tools():
    missing = []
    if not _marker():
        missing.append("marker_single (pip install -e '.[ocr]')")
    if not (os.environ.get("LLAMA_CPP_BINARY") or shutil.which("llama-server")):
        missing.append("llama-server (brew install llama.cpp, or set LLAMA_CPP_BINARY)")
    return missing


def chunk_file(work, chunk):
    return work / "ocr" / f"{chunk[0]:04d}-{chunk[-1]:04d}-{len(chunk)}.md"


def run_chunk(pdf, chunk, work, dpi=192, log=print):
    """OCR one list of 1-based pages; returns the Markdown path. Finished chunks are reused."""
    done = chunk_file(work, chunk)
    if done.exists():
        return done
    tmp = Path(tempfile.mkdtemp(prefix=done.stem + ".", dir=work / "ocr"))
    cmd = [_marker(), str(pdf), "--mode", "vllm", "--highres_image_dpi", str(dpi),
           "--page_range", ",".join(str(p - 1) for p in chunk), "--output_dir", str(tmp)]
    start = time.time()
    with open(work / "ocr" / (done.stem + ".log"), "w") as f:
        code = subprocess.run(cmd, stdout=f, stderr=subprocess.STDOUT).returncode
    found = list(tmp.rglob("*.md"))
    if code != 0 or not found:
        raise RuntimeError(f"Marker failed on pages {chunk[0]}-{chunk[-1]}; see {f.name}")
    images = work / "ocr" / (done.stem + ".images")
    images.mkdir(exist_ok=True)
    for im in found[0].parent.iterdir():
        if im.suffix.lower() in (".png", ".jpg", ".jpeg"):
            im.replace(images / im.name)
    text = found[0].read_text()
    text = re.sub(r"!\[([^\]]*)\]\((?!/)([^)]+)\)", lambda m: f"![{m[1]}]({images / m[2]})", text)
    done.write_text(text)
    log(f"  OCR pages {chunk[0]}-{chunk[-1]}: {(time.time() - start) / len(chunk):.0f} s/page")
    return done


def clean(text):
    """Mechanical fixes to Marker's Markdown."""
    # Marker numbers lists itself, before the book's own label: keep the label, as text, so nothing renumbers it
    label = r"\(?(?:[a-z]|[ivx]{1,4}|\d{1,3})[.)]"

    def outer(m):
        mine, book = m[1].strip("(). "), m[2].strip("(). ")
        if mine.isdigit() and not book.isdigit() and len(book) == 1 and int(mine) != ord(book) - 96:
            return m[0]                         # "3. (a)": exercise 3, part (a)
        return m[2]

    text = re.sub(r"^[ \t]*([-*+]|\(?\w{1,3}[.)])[ \t]+(%s[ \t])" % label, outer, text, flags=re.M)
    text = re.sub(r"^[ \t]*(\(?(?:[a-z]|[ivx]{1,4}|\d{1,3}))([.)])(?=[ \t])", r"\n\1\\\2", text, flags=re.M)
    text = text.replace("$$$$", "$$\n\n$$")
    return text


def clean_math(t):
    """Make Marker's (KaTeX-flavoured) math acceptable to LaTeX."""
    t = re.sub(r"\\tag\*?\{([^{}]*)\}", lambda m: r" \quad (%s)" % m[1].strip("() "), t)
    t = re.sub(r"\\label\{[^{}]*\}", "", t)
    for a, b in (("align", "aligned"), ("gather", "gathered"), ("equation", "aligned"), ("split", "aligned"),
                 ("eqnarray", "aligned")):
        t = re.sub(r"\\(begin|end)\{%s\*?\}" % a, r"\\\1{%s}" % b, t)
    t = re.sub(r"\\bar\s*\{", r"\\overline{", t)
    t = re.sub(r"\\bar\s*(\\[a-zA-Z]+|[a-zA-Z])", r"\\overline{\1}", t)
    return t.strip()


def formulas(ast):
    """The Math nodes of a pandoc AST, in document order (formula n is item n-1)."""
    out = []

    def walk(x):
        if isinstance(x, dict):
            if x.get("t") == "Math":
                out.append(x)
            else:
                for v in x.values():
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(ast["blocks"])
    return out


PANDOC_FROM = "markdown-smart-fancy_lists-citations-raw_tex-implicit_figures"


def _signs(x):
    """Table cells such as "+-" or "--" are signs, not hyphens."""
    if isinstance(x, dict):
        if x.get("t") == "Str" and re.fullmatch(r"[+\-]+", x["c"]):
            return {"t": "Math", "c": [{"t": "InlineMath"}, x["c"]]}
        return {k: _signs(v) for k, v in x.items()}
    return [_signs(v) for v in x] if isinstance(x, list) else x


def _minus(x):
    """A prose "-1" is a minus sign, not a hyphen."""
    if isinstance(x, dict):
        if x.get("t") == "Str":
            return {"t": "Str", "c": re.sub(r"^([(\[{]*)-(?=\d)", "\\1\u2212", x["c"])}
        return {k: _minus(v) for k, v in x.items()} if x.get("t") != "Math" else x
    return [_minus(v) for v in x] if isinstance(x, list) else x


def to_ast(text):
    p = subprocess.run(["pandoc", "-f", PANDOC_FROM, "-t", "json"], input=clean(text),
                       capture_output=True, text=True, check=True)
    ast = json.loads(p.stdout)
    ast["blocks"] = [_signs(b) if b["t"] == "Table" else _minus(b) for b in ast["blocks"]]
    for m in formulas(ast):
        m["c"][1] = clean_math(m["c"][1])
    return ast
