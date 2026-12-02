"""题面硬约束的回归测试（仅标准库 + pytest）。

覆盖：均值/协方差匹配精度、相同图像恒等、Cholesky 正确性、
奇异协方差降级与标记、可逆往返、10 万像素性能预算、
通道错误与奇异矩阵错误可区分。
"""

import math
import random
import time

import pytest

import imgcolortransfer
from imgcolortransfer import (
    ColorTransfer,
    InvalidChannelError,
    InvalidPixelError,
    SingularMatrixError,
)


def _image(seed, h, w, c, correlated=True):
    rng = random.Random(seed)
    img = []
    for _ in range(h):
        row = []
        for _ in range(w):
            base = rng.random() if correlated else 0.0
            px = []
            for k in range(c):
                if correlated:
                    v = 0.5 + 0.35 * (rng.random() - 0.5) + 0.25 * (base - 0.5) * (k + 1) / c
                    px.append(min(1.0, max(0.0, v)))
                else:
                    px.append(rng.random())
            row.append(tuple(px))
        img.append(row)
    return img


def _stats(img):
    c = len(img[0][0])
    n = len(img) * len(img[0])
    means = [sum(px[k] for row in img for px in row) / n for k in range(c)]
    cov = [[0.0] * c for _ in range(c)]
    for row in img:
        for px in row:
            d = [px[k] - means[k] for k in range(c)]
            for i in range(c):
                for j in range(c):
                    cov[i][j] += d[i] * d[j] / n
    return means, cov


def _max_abs(a, b):
    return max(abs(x - y) for ra, rb in zip(a, b) for pa, pb in zip(ra, rb)
               for x, y in zip(pa, pb))


@pytest.mark.parametrize("seed,c", [(1, 1), (2, 2), (3, 3), (4, 4)])
def test_mean_covariance_match_within_tolerance(seed, c):
    ct = ColorTransfer()
    src = _image(seed, 40, 60, c)
    ref = _image(seed + 1000, 40, 60, c, correlated=False)
    out = ct.transfer(src, ref)

    m_out, cov_out = _stats(out)
    m_ref, cov_ref = _stats(ref)
    mean_err = max(abs(a - b) for a, b in zip(m_out, m_ref))
    cov_max = max(abs(cov_out[i][j] - cov_ref[i][j])
                  for i in range(c) for j in range(c))

    assert mean_err <= 1e-9, mean_err
    assert cov_max <= 1e-6, cov_max
    assert ct.mean_diff(src, ref) <= 1e-9
    assert ct.cov_diff(src, ref) <= 1e-6
    assert ct.degraded is False


def test_identity_is_exact():
    ct = ColorTransfer()
    for img in ([[(0.2, 0.3, 0.4)], [(0.4, 0.5, 0.6)]],
                _image(7, 5, 4, 3), _image(8, 6, 6, 1)):
        out = ct.transfer(img, img)
        assert _max_abs(out, img) <= 1e-9
        assert out == img  # 恒等路径逐分量拷贝，严格相等


def test_cholesky_matches_product_and_detects_singular():
    ct = ColorTransfer()
    m = [[2.0, 0.5], [0.5, 2.0]]
    L = ct.cholesky(m)
    assert isinstance(L, list)
    assert abs(L[0][0] ** 2 - 2.0) < 1e-12
    assert abs(L[1][0] * L[0][0] - 0.5) < 1e-12
    assert abs(L[1][0] ** 2 + L[1][1] ** 2 - 2.0) < 1e-12
    assert all(L[i][j] == 0.0 for i in range(2) for j in range(i + 1, 2))

    assert ct.singular([[0.0, 0.0], [0.0, 0.0]]) is True
    assert ct.singular([[1.0, 1.0], [1.0, 1.0]]) is True
    assert ct.singular([[1.0, 0.0], [0.0, 1.0]]) is False
    with pytest.raises(SingularMatrixError):
        ct.cholesky([[0.0, 0.0], [0.0, 0.0]])


def test_singular_covariance_degrades_and_is_flagged():
    ct = ColorTransfer()
    constant_src = [[(0.5, 0.5, 0.5)] for _ in range(60)]
    pd_ref = _image(9, 30, 40, 3)
    out = ct.transfer(constant_src, pd_ref)

    assert isinstance(out, list) and len(out) == 60
    assert all(math.isfinite(v) for row in out for px in row for v in px)
    assert ct.degraded is True
    assert ct.singular_src is True
    assert ct.singular_ref is False
    assert ct.status()["degraded"] is True

    back = ct.invert(out)
    assert _max_abs(back, constant_src) <= 1e-6


def test_roundtrip_reversible():
    ct = ColorTransfer()
    src = _image(12, 50, 50, 3)
    ref = _image(13, 40, 40, 3)
    out = ct.transfer(src, ref)
    assert _max_abs(ct.invert(out), src) <= 1e-6
    assert _max_abs(ct.inverse_transfer(out, src, ref), src) <= 1e-6


def test_channel_and_singular_errors_are_distinguishable():
    ct = ColorTransfer()
    src3 = [[(0.2, 0.3, 0.4)], [(0.4, 0.5, 0.6)]]
    ref3 = [[(0.6, 0.5, 0.4)], [(0.8, 0.7, 0.6)]]
    ref2 = [[(0.6, 0.5)]]

    with pytest.raises(InvalidChannelError):
        ct.transfer([], ref3)
    with pytest.raises(InvalidChannelError):
        ct.transfer(src3, ref2)
    with pytest.raises(InvalidChannelError):
        ct.transfer([[(0.1, 0.2, 0.3)], [(0.1, 0.2)]], ref3)

    with pytest.raises(SingularMatrixError):
        ct.cholesky([[0.0, 0.0], [0.0, 0.0]])

    # 两者都是 ValueError 但类型互不相同
    assert issubclass(InvalidChannelError, ValueError)
    assert issubclass(SingularMatrixError, ValueError)
    assert InvalidChannelError is not SingularMatrixError

    with pytest.raises(InvalidPixelError):
        ct.transfer([[(float("nan"), 0.0, 0.0)]], ref3)
    with pytest.raises(InvalidPixelError):
        ct.transfer([[(2.0, 0.0, 0.0)]], ref3)


def test_deterministic_and_no_mutation():
    ct = ColorTransfer()
    src = [[(0.2, 0.3, 0.4)], [(0.4, 0.5, 0.6)]]
    ref = [[(0.6, 0.5, 0.4)], [(0.8, 0.7, 0.6)]]
    src_snap = [tuple(px) for row in src for px in row]
    ref_snap = [tuple(px) for row in ref for px in row]
    assert ct.transfer(src, ref) == ct.transfer([r[:] for r in src], [r[:] for r in ref])
    assert [tuple(px) for row in src for px in row] == src_snap
    assert [tuple(px) for row in ref for px in row] == ref_snap


def test_100k_pixels_under_900ms():
    ct = ColorTransfer()
    big = _image(20261203, 250, 400, 3)  # 100,000 像素
    ref = _image(42, 50, 40, 3)
    assert sum(len(row) for row in big) == 100_000
    ct.transfer(big, ref)  # 预热
    start = time.perf_counter()
    ct.transfer(big, ref)
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert elapsed_ms <= 900.0, "100k pixels took %.1f ms" % elapsed_ms


def test_public_api_surface():
    assert callable(imgcolortransfer.ColorTransfer)
    ct = imgcolortransfer.ColorTransfer()
    assert isinstance(ct.cholesky([[1.0, 0.0], [0.0, 1.0]]), list)
    assert isinstance(ct.mean_diff(
        [[(0.2, 0.3, 0.4)], [(0.4, 0.5, 0.6)]],
        [[(0.6, 0.5, 0.4)], [(0.8, 0.7, 0.6)]]), float)
    assert isinstance(ct.cov_diff(
        [[(0.2, 0.3, 0.4)], [(0.4, 0.5, 0.6)]],
        [[(0.6, 0.5, 0.4)], [(0.8, 0.7, 0.6)]]), float)
    assert isinstance(ct.singular([[0.0, 0.0], [0.0, 0.0]]), bool)
