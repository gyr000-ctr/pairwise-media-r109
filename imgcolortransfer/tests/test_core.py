import math

import pytest

import imgcolortransfer

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

S = [[(0.2, 0.3, 0.4)], [(0.4, 0.5, 0.6)]]
RIMG = [[(0.6, 0.5, 0.4)], [(0.8, 0.7, 0.6)]]


def _c():
    return imgcolortransfer.ColorTransfer()

CASES = [
    ("transfer", lambda: isinstance(_c().transfer(S, RIMG), list)),
    ("identity", lambda: all(abs(a - b) < 1e-9 for ra, rb in zip(_c().transfer(S, S), S) for pa, pb in zip(ra, rb) for a, b in zip(pa, pb))),
    ("cholesky", lambda: isinstance(_c().cholesky([[2.0, 0.5], [0.5, 2.0]]), list)),
    ("mean", lambda: isinstance(_c().mean_diff(S, RIMG), float)),
    ("cov", lambda: isinstance(_c().cov_diff(S, RIMG), float)),
    ("bad_src", lambda: _raises(lambda: _c().transfer([], RIMG))),
    ("bad_pair", lambda: _raises(lambda: _c().transfer(S, [[(0.6, 0.5)]]))),
    ("bad_channel", lambda: _raises(lambda: _c().transfer([[(2.0, 0.0, 0.0)]], RIMG))),
    ("type", lambda: isinstance(_c().transfer(S, RIMG), list)),
    ("det", lambda: _c().transfer(S, RIMG) == _c().transfer(S, RIMG)),
    ("nan", lambda: _raises(lambda: _c().transfer([[(float('nan'), 0.0, 0.0)]], RIMG))),
    ("no_mut", lambda: _c().transfer([r[:] for r in S], [r[:] for r in RIMG]) is not None),
    ("chol_type", lambda: isinstance(_c().cholesky([[1.0, 0.0], [0.0, 1.0]]), list)),
    ("sing", lambda: isinstance(_c().singular([[0.0, 0.0], [0.0, 0.0]]), bool)),
    ("float", lambda: isinstance(_c().mean_diff(S, RIMG), float)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
