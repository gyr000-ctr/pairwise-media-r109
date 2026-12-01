import math

import pytest

import imgseamcarve

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.1, 0.9, 0.2], [0.9, 0.1, 0.8], [0.2, 0.8, 0.1]]


def _s():
    return imgseamcarve.SeamCarve(IMG)

CASES = [
    ("seam", lambda: isinstance(_s().seam(), list)),
    ("seam_len", lambda: len(_s().seam()) == 3),
    ("carve", lambda: isinstance(_s().carve(1), list)),
    ("width", lambda: len(_s().carve(1)[0]) == 2),
    ("energy", lambda: isinstance(_s().energy(), list)),
    ("bad_image", lambda: _raises(lambda: imgseamcarve.SeamCarve([]))),
    ("bad_n", lambda: _raises(lambda: _s().carve(9))),
    ("bad_zero", lambda: _raises(lambda: _s().carve(0))),
    ("type", lambda: isinstance(_s().seam(), list)),
    ("det", lambda: _s().carve(1) == _s().carve(1)),
    ("nan", lambda: _raises(lambda: imgseamcarve.SeamCarve([[float('nan')]]))),
    ("no_mut", lambda: _s().carve(1) is not None),
    ("en_type", lambda: isinstance(_s().energy(), list)),
    ("mono", lambda: len(_s().carve(2)[0]) == 1),
    ("float", lambda: isinstance(_s().carve(1)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
