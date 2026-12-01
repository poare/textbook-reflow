from reflow import numbers


def book(n=60, front=10, missing=()):
    """Front matter i, ii, ..., then pages 1, 2, ...; chapters open without a number; some pages left out of the PDF."""
    texts = [f"{numbers.to_roman(k)}   Preface\n\nwords" for k in range(1, front + 1)]
    for k in range(1, n + 1):
        if k not in missing:
            texts.append("Chapter\n\nwords 7 words" if k % 15 == 1 else f"{k}    Title 1\n\nwords\nsee page 12 of words")
    return dict(enumerate(texts, 1))


def test_printed_numbers():
    out = numbers.printed(book())
    assert out[1] == "i" and out[10] == "x"
    assert [out[p] for p in (11, 12, 26, 70)] == ["1", "2", "16", "60"]


def test_blank_pages_left_out():
    out = numbers.printed(book(missing={30}))
    assert out[39] == "29" and out[40] == "31" and out[69] == "60"


def test_stored_labels_are_used_only_if_right():
    texts = book()
    right = {p: str(p - 10) if p > 10 else "C%d" % p for p in texts}
    wrong = {p: str(p) for p in texts}
    assert numbers.printed(texts, right) == numbers.printed(texts) == numbers.printed(texts, wrong)
    blank = {p: "" for p in texts}
    assert numbers.printed(blank) == {} and numbers.printed(blank, right)[11] == "1"


def test_roman():
    assert [numbers.to_roman(n) for n in (4, 9, 14, 40)] == ["iv", "ix", "xiv", "xl"]
    assert all(numbers.from_roman(numbers.to_roman(n)) == n for n in range(1, 90))


def test_span():
    names = {5: "1", 6: "2", 7: "3"}
    assert numbers.span(5, 5, names) == "1" and numbers.span(5, 7, names) == "1--3" and numbers.span(4, 5, names) == "1"


def test_bookmarks_and_go_to_page():
    names = {p: str(p - 5) for p in range(6, 40)}
    tex = numbers.tables({1: (6, 6), 2: (6, 15), 3: (15, 16)}, names)
    assert r"\bookmark[level=1,page=2]{p. 10}" in tex and "1<</P(10)>>" in tex and "2<</P(11)>>" in tex
