import math

import pytest

import imglowrank

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

M = [[1.0, 0.0], [0.0, 0.5]]


def _l():
    return imglowrank.LowRank(1, 50)

CASES = [
    ("reconstruct", lambda: isinstance(_l().reconstruct(M), list)),
    ("sing", lambda: isinstance(_l().singular_values(M), list)),
    ("rank1", lambda: abs(_l().reconstruct(M)[1][1]) < 1e-6),
    ("error", lambda: isinstance(_l().error(M), float)),
    ("residual", lambda: isinstance(_l().residual(), float)),
    ("bad_k", lambda: _raises(lambda: imglowrank.LowRank(0, 50))),
    ("bad_iters", lambda: _raises(lambda: imglowrank.LowRank(1, 0))),
    ("bad_matrix", lambda: _raises(lambda: _l().reconstruct([]))),
    ("type", lambda: isinstance(_l().reconstruct(M), list)),
    ("det", lambda: _l().reconstruct(M) == _l().reconstruct(M)),
    ("nan", lambda: _raises(lambda: _l().reconstruct([[float('nan')]]))),
    ("no_mut", lambda: _l().reconstruct([r[:] for r in M]) is not None),
    ("sv_type", lambda: isinstance(_l().singular_values(M), list)),
    ("err_type", lambda: isinstance(_l().error(M), float)),
    ("full", lambda: isinstance(imglowrank.LowRank(2, 50).reconstruct(M), list)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
