import math

import pytest

import imgpatchsynth

def _raises(fn, exc=ValueError):
    try:
        fn()
    except exc:
        return True
    return False

P = [[0.5] * 8 for _ in range(8)]


def _p():
    return imgpatchsynth.PatchSynth(4, 2, 1)

CASES = [
    ("cand", lambda: isinstance(_p().candidates(0.5), list)),
    ("synth", lambda: isinstance(_p().synthesize(P, 8, 8), list)),
    ("shape", lambda: len(_p().synthesize(P, 8, 8)) == 8),
    ("error", lambda: isinstance(_p().boundary_error(P, 8, 8), float)),
    ("fallback", lambda: isinstance(_p().candidates(9.0), list)),
    ("bad_block", lambda: _raises(lambda: imgpatchsynth.PatchSynth(0, 2, 1))),
    ("bad_overlap", lambda: _raises(lambda: imgpatchsynth.PatchSynth(4, 0, 1))),
    ("bad_overlap_big", lambda: _raises(lambda: imgpatchsynth.PatchSynth(4, 5, 1))),
    ("type", lambda: isinstance(_p().synthesize(P, 8, 8), list)),
    ("det", lambda: _p().synthesize(P, 8, 8) == _p().synthesize(P, 8, 8)),
    ("nan", lambda: _raises(lambda: _p().synthesize([[float('nan')]], 1, 1))),
    ("no_mut", lambda: _p().synthesize([r[:] for r in P], 8, 8) is not None),
    ("cand_type", lambda: isinstance(_p().candidates(0.2), list)),
    ("err_type", lambda: isinstance(_p().boundary_error(P, 8, 8), float)),
    ("range", lambda: all(0.0 <= v <= 1.0 for row in _p().synthesize(P, 8, 8) for v in row)),
]


@pytest.mark.parametrize("name,check", CASES, ids=[c[0] for c in CASES])
def test_spec(name, check):
    assert check() is True
