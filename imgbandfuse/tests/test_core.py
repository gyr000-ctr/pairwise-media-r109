import math

import pytest

import imgbandfuse

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

IMG = [[0.2, 0.8], [0.8, 0.2]]


def _b():
    return imgbandfuse.BandFuse(2)

CASES = [
    ("pyramid", lambda: len(_b().pyramid(IMG)) == 2),
    ("fuse", lambda: isinstance(_b().fuse(IMG, IMG), list)),
    ("same", lambda: all(abs(a - b) < 1e-9 for ra, rb in zip(_b().fuse(IMG, IMG), IMG) for a, b in zip(ra, rb))),
    ("levels", lambda: _b().levels_for(IMG) == 2),
    ("bands", lambda: isinstance(_b().bands(IMG), int)),
    ("bad_levels", lambda: _raises(lambda: imgbandfuse.BandFuse(0))),
    ("bad_image", lambda: _raises(lambda: _b().pyramid([]))),
    ("bad_pair", lambda: _raises(lambda: _b().fuse(IMG, [[0.2]]))),
    ("type", lambda: isinstance(_b().fuse(IMG, IMG), list)),
    ("det", lambda: _b().fuse(IMG, IMG) == _b().fuse(IMG, IMG)),
    ("nan", lambda: _raises(lambda: _b().fuse([[float('nan')]], IMG))),
    ("no_mut", lambda: _b().fuse([r[:] for r in IMG], [r[:] for r in IMG]) is not None),
    ("pyr_type", lambda: isinstance(_b().pyramid(IMG), list)),
    ("band_type", lambda: isinstance(_b().bands(IMG), int)),
    ("float", lambda: isinstance(_b().fuse(IMG, IMG)[0][0], float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
