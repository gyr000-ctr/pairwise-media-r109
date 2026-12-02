"""题面约束的强化验收测试（仅标准库 + pytest）。

覆盖：
* 非法块尺寸 / 非法重叠为可区分的异常类型（且都是 ValueError）；
* 剪枝搜索最优候选与全搜索一致（<=1e-12），端到端合成逐元素一致；
* 相邻块重叠边界误差序列单调不增（可观测 history / trace）；
* 输出尺寸与块布局严格一致；
* 同种子完全可复现（同实例重复 / 新实例 / 负种子）；
* 候选桶为空时回退全搜索（candidates 与内部 _pick 两条路径，均有计数）；
* 均值哈希跨实例确定性；
* 1 万块布局在 900ms 内完成（使用题面同款 PatchSynth(4,2,1) 与 8x8 源）。
"""

import math
import random
import time

import pytest

import imgpatchsynth
from imgpatchsynth import (
    PatchSynth,
    PatchSynthError,
    InvalidBlockSizeError,
    InvalidOverlapError,
    InvalidPatchError,
    InvalidSizeError,
)

P_UNIFORM = [[0.5] * 8 for _ in range(8)]


def _random_patch(n, seed):
    rng = random.Random(seed)
    return [[rng.random() for _ in range(n)] for _ in range(n)]


# ---------------------------------------------------------------------------
# 错误分类
# ---------------------------------------------------------------------------

def test_bad_block_size_distinct_from_bad_overlap():
    with pytest.raises(InvalidBlockSizeError):
        PatchSynth(0, 2, 1)
    with pytest.raises(InvalidBlockSizeError):
        PatchSynth(-4, 2, 1)
    with pytest.raises(InvalidOverlapError):
        PatchSynth(4, 0, 1)
    with pytest.raises(InvalidOverlapError):
        PatchSynth(4, 5, 1)
    with pytest.raises(InvalidOverlapError):
        PatchSynth(3, 3, 1)
    # 两类错误可区分，但都能被既有契约的 ValueError 统一捕获。
    assert InvalidBlockSizeError is not InvalidOverlapError
    assert issubclass(InvalidBlockSizeError, ValueError)
    assert issubclass(InvalidOverlapError, ValueError)
    assert issubclass(InvalidBlockSizeError, PatchSynthError)
    assert issubclass(InvalidOverlapError, PatchSynthError)
    with pytest.raises(ValueError):
        PatchSynth(0, 2, 1)
    with pytest.raises(ValueError):
        PatchSynth(4, 0, 1)


def test_invalid_patch_and_size():
    s = PatchSynth(4, 2, 1)
    for bad in ([[float("nan")]], [[float("inf")]], [[]], [],
                [[1.0, 0.5], [0.5]], [[1.0, "x"]]):
        with pytest.raises(ValueError):
            s.synthesize(bad, 1, 1)
    with pytest.raises(InvalidSizeError):
        s.synthesize(P_UNIFORM, 0, 1)
    with pytest.raises(InvalidSizeError):
        s.synthesize(P_UNIFORM, 1, -2)
    with pytest.raises(InvalidPatchError):
        s.bucket_hash(float("nan"))


# ---------------------------------------------------------------------------
# 尺寸 / 布局
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("w,h", [(8, 8), (1, 1), (1, 8), (8, 1), (2, 3),
                                 (9, 9), (11, 7), (13, 13), (202, 202)])
def test_output_shape_matches_layout(w, h):
    s = PatchSynth(4, 2, 1)
    out = s.synthesize(P_UNIFORM, w, h)
    assert len(out) == h
    assert all(len(row) == w for row in out)
    layout = s.layout(w, h)
    assert len(layout) == s.block_count(w, h) == len(s.last_layout)
    assert s.last_layout == layout
    W, H = s.layout_dimensions(w, h)
    assert W >= w and H >= h
    assert all(0.0 <= v <= 1.0 for row in out for v in row)


def test_grid_aligned_layout_exact_size():
    # (block, overlap)=(4,2) -> step=2；8 = 2 + 3*2，与公开用例一致。
    s = PatchSynth(4, 2, 1)
    assert s.layout_dimensions(8, 8) == (8, 8)
    assert s.block_count(8, 8) == 9


# ---------------------------------------------------------------------------
# 可复现 / 不变性
# ---------------------------------------------------------------------------

def test_same_seed_fully_reproducible():
    patch = _random_patch(20, 7)
    s = PatchSynth(4, 2, 123)
    first = s.synthesize(patch, 26, 26)
    again_same_instance = s.synthesize(patch, 26, 26)
    new_instance = PatchSynth(4, 2, 123).synthesize(patch, 26, 26)
    assert first == again_same_instance == new_instance


@pytest.mark.parametrize("seed", [-1, 0, 1, 999, "seed-x", 3.14])
def test_seed_variants_deterministic(seed):
    patch = _random_patch(14, 3)
    a = PatchSynth(4, 2, seed).synthesize(patch, 18, 18)
    b = PatchSynth(4, 2, seed).synthesize(patch, 18, 18)
    assert a == b


def test_input_patch_not_mutated():
    patch = _random_patch(16, 5)
    snapshot = [row[:] for row in patch]
    PatchSynth(4, 2, 1).synthesize(patch, 20, 20)
    assert patch == snapshot


# ---------------------------------------------------------------------------
# 剪枝 vs 全搜索一致性
# ---------------------------------------------------------------------------

def test_pruned_equals_full_end_to_end_greedy():
    patch = _random_patch(24, 11)
    s = PatchSynth(4, 2, 1)
    report = s.pruning_equivalence(patch, 28, 28)
    assert report["identical"] is True
    assert report["max_abs_diff"] <= 1e-12


def test_pick_matches_full_search_many_queries():
    rng = random.Random(2024)
    for b, o, n in [(4, 2, 12), (8, 4, 16), (5, 2, 10)]:
        patch = _random_patch(n, seed=b * 31 + o)
        s = PatchSynth(b, o, 1)
        s.set_patch(patch)
        offsets = s._both_offsets()
        shape = s._shape(offsets)
        for _ in range(40):
            query = tuple(rng.random() for _ in range(len(offsets)))
            full_idx, full_sse = s._full_min(shape, query)
            pruned_idx, pruned_sse = s._pick(offsets, query)
            assert pruned_idx == full_idx
            assert abs(pruned_sse - full_sse) <= 1e-12


# ---------------------------------------------------------------------------
# 单调不增边界误差
# ---------------------------------------------------------------------------

def test_boundary_error_history_monotone():
    patch = _random_patch(22, 9)
    s = PatchSynth(4, 2, 7)
    s.synthesize(patch, 28, 28)

    history = s.last_error_history
    trace = s.trace()
    assert len(history) >= 2
    assert all(history[i] >= history[i + 1] - 1e-12
               for i in range(len(history) - 1))
    assert all(trace[i] >= trace[i + 1] - 1e-12
               for i in range(len(trace) - 1))

    errors = s.overlap_errors()
    assert isinstance(errors, list) and errors
    assert all(isinstance(v, float) and v >= 0.0 for v in errors)
    assert abs(s.boundary_error(patch, 28, 28) - math.fsum(errors)) < 1e-9
    # 无参访问返回最近一次记录。
    assert s.error_history() == history


def test_monotone_on_structured_texture():
    n = 24
    patch = [[0.5 + 0.3 * math.sin(2 * math.pi * (x + y) / 8)
              for x in range(n)] for y in range(n)]
    s = PatchSynth(4, 2, 2)
    s.synthesize(patch, 30, 30)
    hist = s.error_history()
    assert all(hist[i] >= hist[i + 1] - 1e-12 for i in range(len(hist) - 1))
    assert hist[-1] <= hist[0] + 1e-12


# ---------------------------------------------------------------------------
# 空桶回退
# ---------------------------------------------------------------------------

def test_candidates_empty_bucket_falls_back_to_all():
    s = PatchSynth(4, 2, 1)
    s.set_patch(P_UNIFORM)
    all_positions = s.all_candidates()
    assert len(all_positions) == (8 - 4 + 1) ** 2  # 25

    # 0.5 命中均匀纹理的唯一均值桶 -> 桶内即全部候选（原始下标）。
    assert s.candidates(0.5) == all_positions
    assert s.last_candidates_fallback is False

    # 9.0 远超 [0,1] 均值范围 -> 桶为空 -> 回退全搜索集合。
    assert s.candidates(9.0) == all_positions
    assert s.last_candidates_fallback is True
    assert s.candidates_fallbacks >= 1

    # 未提供源纹理的全新实例，candidates 仍返回 list（公开契约）。
    fresh = PatchSynth(4, 2, 1)
    assert isinstance(fresh.candidates(0.5), list)
    assert isinstance(fresh.candidates(9.0), list)


def test_pick_empty_bucket_falls_back_to_full_search():
    s = PatchSynth(4, 2, 1)
    s.set_patch(P_UNIFORM)
    offsets = s._both_offsets()
    query = (9.0,) * len(offsets)
    before = s.empty_bucket_fallbacks
    idx, sse = s._pick(offsets, query)
    shape = s._shape(offsets)
    full_idx, full_sse = s._full_min(shape, query)
    assert s.last_fallback == "empty_bucket"
    assert s.empty_bucket_fallbacks == before + 1
    assert idx == full_idx
    assert abs(sse - full_sse) <= 1e-12


def test_hash_buckets_deterministic():
    a = PatchSynth(4, 2, 1)
    b = PatchSynth(4, 2, 1)
    assert a.bucket_hash(0.5) == b.bucket_hash(0.5)
    assert a.bin_index(0.1) != a.bin_index(0.9)
    # 混合哈希为非平凡整数且确定性。
    assert isinstance(a.bucket_hash(0.5), int)
    assert a.bucket_hash(0.5) != a.bin_index(0.5)


# ---------------------------------------------------------------------------
# 性能：1 万块 <= 900 ms（题面同款配置）
# ---------------------------------------------------------------------------

def test_ten_thousand_blocks_under_900ms_uniform():
    s = PatchSynth(4, 2, 1)
    assert s.block_count(202, 202) == 10000  # nx=ny=100
    timings = []
    for _ in range(2):
        t0 = time.perf_counter()
        out = s.synthesize(P_UNIFORM, 202, 202)
        timings.append((time.perf_counter() - t0) * 1000.0)
    assert len(out) == 202 and all(len(r) == 202 for r in out)
    assert min(timings) < 900.0, f"timings={timings}"


def test_ten_thousand_blocks_under_900ms_random8():
    patch = _random_patch(8, 0)
    s = PatchSynth(4, 2, 1)
    t0 = time.perf_counter()
    s.synthesize(patch, 202, 202)
    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    assert s.block_count(202, 202) == 10000
    assert elapsed_ms < 900.0, f"elapsed={elapsed_ms:.1f}ms"
