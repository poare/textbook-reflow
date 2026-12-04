import pytest

from reflow import build


def test_named_device():
    assert build.parse_device("move") == ("move", build.DEVICES["move"])
    assert build.parse_device("move", 0.3)[1][2] == 0.3


def test_screen_in_inches_or_pixels():
    assert build.parse_device("6.2x8.3") == ("6.2x8.3", (6.2, 8.3, build.MARGIN))
    assert build.parse_device("1404x1872@226", 0.2) == ("1404x1872@226", (6.212, 8.283, 0.2))


def test_unknown_device_is_refused():
    with pytest.raises(ValueError):
        build.parse_device("kindle")
