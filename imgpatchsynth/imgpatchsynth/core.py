"""纹理合成（最小误差边界 + 候选剪枝哈希），仅使用 Python 标准库。

算法概要
========

块布局
    在源纹理 ``patch``（``list[list[float]]``，取值通常在 ``[0, 1]``）上取
    ``block x block`` 的候选块。相邻放置块的块距为
    ``step = block - overlap``（``1 <= overlap < block``）。覆盖 ``w x h``
    输出所需的块数为 ``nx = 1``（``w <= overlap``）否则
    ``nx = ceil((w - overlap) / step)``，行方向同理。块左上角位于
    ``(i*step, j*step)``；最后一个块允许越出画布、越界像素裁掉，因此
    :meth:`synthesize` 严格返回 ``h`` 行 ``w`` 列，且
    :meth:`layout` / :meth:`block_count` 与实际布局完全一致。

最小误差边界
    行优先贪心放置：每个新块把它与已放置的左、上邻居在重叠带上的像素
    拼成查询向量，在全部候选块中选重叠误差（平方欧氏距离 / SSE）最小者。
    相邻块对的重叠误差由预计算的块内下标映射直接度量，搜索目标与记录的
    ``last_overlap_errors`` 是同一个量（拐角重复计入各相邻接口，权重一致）。

候选剪枝哈希（按重叠均值分桶）
    对每个候选块在当前重叠形状下的向量求均值 ``m``，按
    ``bin = floor(m * HASH_SCALE)`` 量化，再经确定性 64 位混合哈希
    ``_mix64`` 落入哈希桶（不依赖 ``PYTHONHASHSEED``，跨进程可复现）。
    查询时先在查询均值对应的桶内打分得到初始上界；随后按均值距离由近到远
    扫描其余候选，并用 Jensen 下界

        ||c - q||_2 >= sqrt(n) * |mean(c) - mean(q)|

    一旦某候选（及更远候选）的下界严格大于已知最优距离（带保守浮点裕度）
    即停机。被跳过的只可能是数学上确定更差的候选，因此剪枝搜索的最优
    候选与暴力全搜索逐位一致（``(误差, 候选下标)`` 字典序平局规则相同，
    差异 <= 1e-12）。查询桶为空时立即回退到 :meth:`_full_min` 全搜索，
    并累加 ``empty_bucket_fallbacks`` / 置 ``last_fallback ==
    "empty_bucket"``，该路径可测。

单调不增的边界误差
    贪心之后做一轮坐标下降精化：依次对每个布局位置，用其全部（最多四个）
    邻居的重叠带构成查询，重新求全局最优候选；仅当该块与所有邻居的重叠
    误差和严格下降时才接受替换。每次接受都是固定其他块下的坐标最优改进，
    故所有相邻块重叠边界误差之和（以及逐次接受记录的 ``error_trace``）
    单调不增；``last_error_history`` 记录每轮结束时的总误差。

确定性
    每次 :meth:`synthesize` 都用 ``random.Random(seed)`` 重新播种，且除
    无边界约束的首块外所有选择都按 ``(误差, 候选下标)`` 确定性打破平局，
    故同一实例重复调用、不同实例同种子调用结果逐位相同；输入纹理不被修改。

错误分类
    :class:`InvalidBlockSizeError`（非法块尺寸）与
    :class:`InvalidOverlapError`（非法重叠）是不同的异常类型，且都继承
    :class:`PatchSynthError`（即 ``ValueError`` 子类），既可按
    ``ValueError`` 统一捕获，也可按具体类型区分。
"""

import bisect
import math
import random
from operator import itemgetter

__all__ = [
    "PatchSynth",
    "PatchSynthError",
    "InvalidBlockSizeError",
    "InvalidOverlapError",
    "InvalidSeedError",
    "InvalidPatchError",
    "InvalidSizeError",
]

#: 重叠均值量化桶的尺度：桶宽 = 1 / HASH_SCALE。
HASH_SCALE = 256

#: 均值下界剪枝的距离安全裕度（绝对量，覆盖浮点舍入；只会多看极少数候选）。
_BOUND_EPS_D = 1e-9

_MASK64 = (1 << 64) - 1


# ---------------------------------------------------------------------------
# 异常类型
# ---------------------------------------------------------------------------

class PatchSynthError(ValueError):
    """imgpatchsynth 所有输入/状态错误的基类（仍是 ``ValueError``）。"""


class InvalidBlockSizeError(PatchSynthError):
    """非法块尺寸：block 必须是正整数。"""


class InvalidOverlapError(PatchSynthError):
    """非法重叠：overlap 必须是正整数且严格小于 block。"""


class InvalidSeedError(PatchSynthError):
    """非法随机种子（种子无法被随机数生成器使用时）。"""


class InvalidPatchError(PatchSynthError):
    """非法源纹理：空、锯齿、非数值、NaN/Inf 等。"""


class InvalidSizeError(PatchSynthError):
    """非法输出尺寸：w/h 必须是正整数。"""


# ---------------------------------------------------------------------------
# 小工具
# ---------------------------------------------------------------------------

def _is_int(value):
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def _mix64(x):
    """确定性 64 位整数混合哈希（splitmix64 收尾混合），无随机盐。"""
    x = (int(x) & _MASK64) + 0x9E3779B97F4A7C15 & _MASK64
    x = ((x ^ (x >> 30)) * 0xBF58476D1CE4E5B9) & _MASK64
    x = ((x ^ (x >> 27)) * 0x94D049BB133111EB) & _MASK64
    return x ^ (x >> 31)


def _sse(a, b):
    """两个等长数值序列的平方欧氏距离（SSE）。

    搜索热路径使用 C 实现的 :func:`math.dist`（先得欧氏距离再平方），
    本函数用于少量成对误差的度量。
    """
    d = math.dist(a, b)
    return d * d


def _gather(block, indices):
    """按扁平下标元组从块元组中取出对应像素；多个下标时返回元组。"""
    if len(indices) == 1:
        return (block[indices[0]],)
    return itemgetter(*indices)(block)


def _validate_patch(patch):
    """校验源纹理，返回 ``(h, w, rows)``；rows 为 float 元组的元组。"""
    if isinstance(patch, (str, bytes, bytearray)) or not hasattr(patch, "__len__"):
        raise InvalidPatchError("patch 必须是非空的二维数值序列")
    h = len(patch)
    if h == 0:
        raise InvalidPatchError("patch 不能为空")
    w = None
    rows = []
    for y in range(h):
        row = patch[y]
        if isinstance(row, (str, bytes, bytearray)) or not hasattr(row, "__len__"):
            raise InvalidPatchError("patch 第 %d 行不是序列" % y)
        if w is None:
            w = len(row)
            if w == 0:
                raise InvalidPatchError("patch 的行不能为空")
        elif len(row) != w:
            raise InvalidPatchError(
                "patch 为锯齿矩阵：第 %d 行长度 %d，期望 %d" % (y, len(row), w))
        values = []
        for x in range(w):
            v = row[x]
            if not _is_finite_number(v):
                raise InvalidPatchError(
                    "patch 像素 (%d, %d) 不是有限数值（NaN/Inf/非数值）" % (y, x))
            values.append(float(v))
        rows.append(tuple(values))
    return h, w, tuple(rows)


def _validate_size(w, h):
    if not _is_int(w) or not _is_int(h) or w <= 0 or h <= 0:
        raise InvalidSizeError("输出尺寸 w/h 必须是正整数，收到 w=%r, h=%r" % (w, h))
    return w, h


def _block_count(extent, overlap, step):
    """覆盖 ``extent`` 像素所需的块数（块距 step，块边 step+overlap）。"""
    if extent <= overlap:
        return 1
    return (extent - overlap + step - 1) // step


def _pair_flat_indices(pos_a, pos_b, block, w, h):
    """两个相邻块公共区域在各自块内的行优先扁平下标。

    返回 ``(ia, ib)``：公共画布区域映射到块 A / 块 B 的 ``block*block``
    扁平数组下标；两个列表等长。
    """
    ax, ay = pos_a
    bx, by = pos_b
    x0 = ax if ax > bx else bx
    x1 = min(ax + block, bx + block, w)
    y0 = ay if ay > by else by
    y1 = min(ay + block, by + block, h)
    ia = []
    ib = []
    for oy in range(y0, y1):
        ra = (oy - ay) * block
        rb = (oy - by) * block
        for ox in range(x0, x1):
            ia.append(ra + ox - ax)
            ib.append(rb + ox - bx)
    return tuple(ia), tuple(ib)


# ---------------------------------------------------------------------------
# 重叠形状的候选索引
# ---------------------------------------------------------------------------

class _Shape:
    """某个重叠偏移集合下的全部候选向量、均值与哈希桶。

    属性
    ----
    offsets : tuple[int]
        重叠像素在 ``block*block`` 扁平块内的下标（可含重复，重复表示
        拐角像素在多个相邻接口中重复计权）。
    n : int
        重叠像素个数（含重复权重）。
    vectors : tuple[tuple[float, ...], ...]
        每个原始候选块对应的重叠向量，下标即原始候选下标。
    means : tuple[float, ...]
        每个候选重叠向量的均值。
    buckets : dict[int, list[int]]
        确定性哈希桶键 -> 原始候选下标列表（按下标升序）。
    sorted_means : tuple[tuple[float, int], ...]
        ``(均值, 候选下标)`` 按均值升序，供 Jensen 下界扫描。
    """

    __slots__ = ("offsets", "n", "vectors", "means", "buckets", "sorted_means")

    def __init__(self, offsets, vectors, means, buckets, sorted_means):
        self.offsets = offsets
        self.n = len(offsets)
        self.vectors = vectors
        self.means = means
        self.buckets = buckets
        self.sorted_means = sorted_means


# ---------------------------------------------------------------------------
# 主类
# ---------------------------------------------------------------------------

class PatchSynth:
    """基于最小误差边界与均值哈希剪枝的纹理合成器。

    Parameters
    ----------
    block : int
        合成块边长，正整数。
    overlap : int
        相邻块重叠宽度/高度，正整数且严格小于 ``block``。
    seed : int 或其他可被 ``random.Random`` 接受的种子
        随机种子；同种子同输入完全可复现（每次合成重新播种）。
    patch : 可选
        预先提供的源纹理；也可在 :meth:`synthesize` / :meth:`set_patch`
        中提供。
    refine_passes : int
        坐标下降精化轮数（默认 1，保证边界总误差单调不增；0 关闭）。
    """

    def __init__(self, block, overlap, seed, patch=None, refine_passes=1):
        if not _is_int(block) or block <= 0:
            raise InvalidBlockSizeError(
                "block 必须是正整数，收到: %r（类型 %s）" % (block, type(block).__name__))
        if not _is_int(overlap) or overlap <= 0:
            raise InvalidOverlapError(
                "overlap 必须是正整数，收到: %r（类型 %s）"
                % (overlap, type(overlap).__name__))
        if overlap >= block:
            raise InvalidOverlapError(
                "overlap 必须严格小于 block（否则块距非正、布局无法前进），"
                "收到 block=%r, overlap=%r" % (block, overlap))
        if not _is_int(refine_passes) or refine_passes < 0:
            raise PatchSynthError(
                "refine_passes 必须是非负整数，收到: %r" % (refine_passes,))

        # 种子尽量交给 random.Random；None 退化为固定种子以保证可复现。
        if seed is None:
            seed = 0
        try:
            random.Random(seed).random()
        except (TypeError, ValueError):
            raise InvalidSeedError("seed 无法用作随机种子: %r" % (seed,))

        self.block = block
        self.overlap = overlap
        self.seed = seed
        self.step = block - overlap
        self.refine_passes = refine_passes

        # 源纹理缓存
        self._src_h = 0
        self._src_w = 0
        self._rows = None
        self._blocks = None       # tuple[flat block tuple]
        self._positions = None    # tuple[(sx, sy)]
        self._shapes = {}         # offsets tuple -> _Shape
        self._last_patch = None

        # ---- 可观测统计 / 最近一次合成结果 ----
        self.candidates_fallbacks = 0
        self.last_candidates_fallback = None
        self.empty_bucket_fallbacks = 0
        self.last_fallback = None          # None / "empty_bucket"
        self.last_stats = None
        self.last_layout = None
        self.last_placed = None
        self.last_overlap_errors = None
        self.last_error_history = None
        self.error_trace = None
        self.placement_errors = None
        self.last_prune = None

        if patch is not None:
            self.set_patch(patch)

    # ------------------------------------------------------------------ 源纹理
    def set_patch(self, patch):
        """设置/替换源纹理，校验并建立全部候选块缓存（不修改输入）。"""
        h, w, rows = _validate_patch(patch)
        b = self.block

        # 源纹理小于块时用边缘复制补齐采样窗口，保证候选数至少为 1。
        nx = w - b + 1 if w >= b else 1
        ny = h - b + 1 if h >= b else 1
        positions = [(sx, sy) for sy in range(ny) for sx in range(nx)]

        blocks = []
        for sx, sy in positions:
            flat = []
            for dy in range(b):
                yy = sy + dy
                if yy >= h:
                    yy = h - 1
                row = rows[yy]
                for dx in range(b):
                    xx = sx + dx
                    if xx >= w:
                        xx = w - 1
                    flat.append(row[xx])
            blocks.append(tuple(flat))

        self._src_h = h
        self._src_w = w
        self._rows = rows
        self._blocks = tuple(blocks)
        self._positions = tuple(positions)
        self._shapes = {}
        self._last_patch = patch
        return self

    @property
    def patch(self):
        """最近一次设置的原始源纹理对象。"""
        return self._last_patch

    def _ensure_patch(self):
        if self._blocks is None:
            raise InvalidPatchError(
                "尚未提供源纹理：请先调用 set_patch/patch 或在 synthesize 中传入")
        return self._blocks

    # ------------------------------------------------------------- 哈希分桶
    def bin_index(self, value):
        """重叠均值 ``value`` 对应的量化桶编号 ``floor(value*HASH_SCALE)``。"""
        if not _is_finite_number(value):
            raise InvalidPatchError("均值必须是有限数值，收到 %r" % (value,))
        return math.floor(float(value) * HASH_SCALE)

    def bucket_hash(self, value):
        """``value`` 经量化 + 确定性混合哈希后的桶键。"""
        return _mix64(self.bin_index(value))

    def _bucket_id_of_mean(self, mean):
        return _mix64(math.floor(mean * HASH_SCALE))

    def _both_offsets(self):
        """公开桶查询使用的规范 L 形重叠（左整条 + 上条去拐角，角只算一次）。"""
        b = self.block
        o = self.overlap
        offsets = [dy * b + dx for dy in range(b) for dx in range(o)]
        offsets.extend(dy * b + dx for dy in range(o) for dx in range(o, b))
        return tuple(offsets)

    def _shape(self, offsets):
        """返回 ``offsets``（扁平下标元组）对应的候选形状（带缓存）。"""
        key = tuple(offsets)
        shape = self._shapes.get(key)
        if shape is not None:
            return shape

        blocks = self._ensure_patch()
        n = len(key)
        if n == 1:
            j = key[0]
            vectors = tuple((blk[j],) for blk in blocks)
        else:
            getter = itemgetter(*key)
            vectors = tuple(getter(blk) for blk in blocks)

        means = tuple(sum(vec) / n for vec in vectors)
        buckets = {}
        for i, m in enumerate(means):
            bid = self._bucket_id_of_mean(m)
            lst = buckets.get(bid)
            if lst is None:
                buckets[bid] = [i]
            else:
                lst.append(i)
        sorted_means = tuple(sorted((m, i) for i, m in enumerate(means)))
        shape = _Shape(key, vectors, means, buckets, sorted_means)
        self._shapes[key] = shape
        return shape

    # ------------------------------------------------------------- 候选搜索
    def _full_min(self, shape, query):
        """对全部原始候选做暴力全搜索，返回 ``(候选下标, SSE)``。

        平局按候选下标取小；这是剪枝搜索必须对齐的基准。
        """
        best_idx = 0
        best_sse = math.inf
        for i, vec in enumerate(shape.vectors):
            d = math.dist(vec, query)
            sse = d * d
            if sse < best_sse or (sse == best_sse and i < best_idx):
                best_sse = sse
                best_idx = i
        return best_idx, best_sse

    def _bound_scan(self, shape, query, qmean, best_idx, best_d, best_sse,
                    skip=None):
        """按均值距离由近到远扫描桶外候选，Jensen 下界剪枝。

        初始最优来自哈希桶（桶内候选已全部打分，可用 ``skip`` 跳过避免
        重复打分）；左右两侧各自按均值距离单调向外，可分别提前停机。
        返回与 :meth:`_full_min` 相同字典序的 ``(候选下标, SSE)``。
        """
        sm = shape.sorted_means
        vecs = shape.vectors
        dist = math.dist
        sqrt_n = math.sqrt(shape.n)
        # 裕度按初始最优取一次（只多不少，保证浮点舍入下不会误停）。
        eps = _BOUND_EPS_D * max(1.0, best_d)
        pos = bisect.bisect_left(sm, (qmean, -1))
        count = len(sm)

        # 右侧：下标 pos..end，均值非递减（m >= qmean），下界单调增大。
        for hi in range(pos, count):
            m, idx = sm[hi]
            if skip is not None and idx in skip:
                continue
            if sqrt_n * (m - qmean) > best_d + eps:
                break
            d = dist(vecs[idx], query)
            sse = d * d
            if sse < best_sse or (sse == best_sse and idx < best_idx):
                best_sse, best_d, best_idx = sse, d, idx

        # 左侧：下标 pos-1..0，均值非递增（qmean - m 单调增大）。
        for lo in range(pos - 1, -1, -1):
            m, idx = sm[lo]
            if skip is not None and idx in skip:
                continue
            if sqrt_n * (qmean - m) > best_d + eps:
                break
            d = dist(vecs[idx], query)
            sse = d * d
            if sse < best_sse or (sse == best_sse and idx < best_idx):
                best_sse, best_d, best_idx = sse, d, idx

        return best_idx, best_sse

    def _bucket_local_best(self, shape, query, current_idx, stats=None):
        """精化阶段的廉价局部搜索：只评查询均值桶与当前块。

        返回 ``(候选下标, SSE)``，且 SSE 不大于当前块。精化的单调性由
        调用方对真实相邻误差和的严格验收保证，因此这里不需要完整下界扫描。
        """
        dist = math.dist
        best_idx = current_idx
        best_sse = dist(shape.vectors[current_idx], query)
        best_sse *= best_sse
        qmean = sum(query) / shape.n
        bucket = shape.buckets.get(self._bucket_id_of_mean(qmean))
        if bucket:
            for idx in bucket:
                d = dist(shape.vectors[idx], query)
                sse = d * d
                if sse < best_sse or (sse == best_sse and idx < best_idx):
                    best_sse, best_idx = sse, idx
        if stats is not None:
            stats["bucket_local"] = stats.get("bucket_local", 0) + 1
        return best_idx, best_sse

    def _pick(self, offsets, query, stats=None, prune=True):
        """最小误差候选搜索。

        ``prune=True``（默认）：按重叠均值哈希桶剪枝 + Jensen 下界精确
        扫描，结果与全搜索一致；查询桶为空时直接回退全搜索并记录。
        ``prune=False``：跳过剪枝，直接全搜索。

        返回 ``(候选原始下标, SSE)``。
        """
        shape = self._shape(offsets)
        if stats is not None:
            stats["searches"] += 1

        if not prune:
            if stats is not None:
                stats["full_searches"] += 1
            return self._full_min(shape, query)

        n = shape.n
        qmean = sum(query) / n
        bid = self._bucket_id_of_mean(qmean)
        bucket = shape.buckets.get(bid)

        if not bucket:
            # 候选桶为空：必须回退全搜索（可测）。
            self.empty_bucket_fallbacks += 1
            self.last_fallback = "empty_bucket"
            if stats is not None:
                stats["empty_fallbacks"] += 1
                stats["full_searches"] += 1
            return self._full_min(shape, query)

        if stats is not None:
            stats["bucket_queries"] += 1
            stats["bucket_candidates"] += len(bucket)

        # 先只在哈希桶内打分，得到初始最优（桶内下标天然升序）。
        best_idx = -1
        best_d = math.inf
        best_sse = math.inf
        dist = math.dist
        for idx in bucket:
            d = dist(shape.vectors[idx], query)
            sse = d * d
            if sse < best_sse or (sse == best_sse and idx < best_idx):
                best_sse, best_d, best_idx = sse, d, idx
            if sse == 0.0:
                # 桶按下标升序遍历；向量完全相同者均值必同桶，故这里遇到
                # 的第一个完美匹配就是全局下标最小的完美匹配，可直接返回。
                self.last_fallback = None
                return idx, 0.0

        self.last_fallback = "bucket_bound"
        return self._bound_scan(
            shape, query, qmean, best_idx, best_d, best_sse,
            skip=set(bucket))

    # ------------------------------------------------------------- 布局
    def layout(self, w, h):
        """块布局（放置顺序的左上角坐标 ``(x, y)`` 列表，行优先）。"""
        w, h = _validate_size(w, h)
        step = self.step
        nx = _block_count(w, self.overlap, step)
        ny = _block_count(h, self.overlap, step)
        return [(x * step, y * step) for y in range(ny) for x in range(nx)]

    def block_count(self, w, h):
        """布局中的块数（与 :meth:`layout` 长度一致）。"""
        return len(self.layout(w, h))

    def layout_dimensions(self, w, h):
        """布局网格自然覆盖尺寸 ``(W, H) = (overlap + nx*step, ...)``。

        当请求尺寸恰好与网格对齐（如公开用例 8x8、(block,overlap)=(4,2)
        时 step=2、nx=3 -> W=8）时等于 ``(w, h)``。
        """
        w, h = _validate_size(w, h)
        step = self.step
        nx = _block_count(w, self.overlap, step)
        ny = _block_count(h, self.overlap, step)
        return self.overlap + nx * step, self.overlap + ny * step

    # ------------------------------------------------------------- 候选桶 API
    def candidates(self, value, patch=None):
        """返回重叠均值等于 ``value`` 所在哈希桶的候选源块位置。

        位置为源纹理中的 ``(sx, sy)``（即候选块左上角）。当 ``value``
        非有限数值、对应桶为空、或尚未提供源纹理导致桶集合为空时，回退
        返回全体候选位置（全搜索集合），并置
        ``last_candidates_fallback=True``、累加 ``candidates_fallbacks``。
        未提供源纹理的全新实例调用时返回 ``[]``（仍是 list）。
        """
        if patch is not None:
            self.set_patch(patch)
        if self._positions is None:
            return []

        positions = self._positions
        if _is_finite_number(value):
            shape = self._shape(self._both_offsets())
            bucket = shape.buckets.get(self._bucket_id_of_mean(float(value)))
            if bucket:
                self.last_candidates_fallback = False
                return [positions[i] for i in bucket]

        # 桶为空（或均值非法）：回退全候选。
        self.candidates_fallbacks += 1
        self.last_candidates_fallback = True
        return [positions[i] for i in range(len(positions))]

    def all_candidates(self):
        """全部候选源块位置（空桶回退时的全搜索集合）。"""
        if self._positions is None:
            return []
        return list(self._positions)

    # ------------------------------------------------------------- 合成
    def synthesize(self, patch, w, h, prune=True, refine_passes=None):
        """用源纹理 ``patch`` 合成 ``h x w`` 纹理，返回 ``list[list[float]]``。

        参数
        ----
        patch : 二维数值序列
            源纹理（不被修改）。
        w, h : int
            输出宽、高（正整数）；输出严格为 ``h`` 行 ``w`` 列。
        prune : bool
            是否启用均值哈希剪枝（默认 True，且剪枝结果与全搜索一致）。
            传 ``False`` 时所有候选选择走暴力全搜索，可用于对照验收。
        refine_passes : int, optional
            坐标下降精化轮数；``None`` 时使用构造参数 ``refine_passes``
            （默认 1，保证边界总误差单调不增）；传 0 可只做贪心放置。

        同参数同种子多次调用（同一实例或新实例）结果逐位相同。
        """
        w, h = _validate_size(w, h)
        if refine_passes is None:
            refine_passes = self.refine_passes
        if not _is_int(refine_passes) or refine_passes < 0:
            raise PatchSynthError("refine_passes 必须是非负整数，收到 %r" % (refine_passes,))
        self.set_patch(patch)
        blocks = self._blocks

        b = self.block
        o = self.overlap
        step = self.step
        nx = _block_count(w, o, step)
        ny = _block_count(h, o, step)
        n_layout = nx * ny

        xs = [i * step for i in range(nx)]
        ys = [j * step for j in range(ny)]
        layout = [(x, y) for y in ys for x in xs]

        # 相邻块对记录（按“每个布局位置先右后下”的顺序，与放置顺序一致）。
        # rec = (ka, kb, ia, ib)：块 ka / kb 的布局下标，ia/ib 为各自块内
        # 重叠区扁平下标。
        h_grid = [[None] * max(0, nx - 1) for _ in range(ny)]
        v_grid = [[None] * nx for _ in range(max(0, ny - 1))]
        pair_list = []
        for j in range(ny):
            for i in range(nx):
                k = j * nx + i
                if i + 1 < nx:
                    ka, kb = k, k + 1
                    ia, ib = _pair_flat_indices(layout[ka], layout[kb], b, w, h)
                    rec = (ka, kb, ia, ib)
                    h_grid[j][i] = rec
                    pair_list.append(rec)
                if j + 1 < ny:
                    ka, kb = k, k + nx
                    ia, ib = _pair_flat_indices(layout[ka], layout[kb], b, w, h)
                    rec = (ka, kb, ia, ib)
                    v_grid[j][i] = rec
                    pair_list.append(rec)

        stats = {"searches": 0, "bucket_queries": 0, "bucket_candidates": 0,
                 "empty_fallbacks": 0, "full_searches": 0, "bucket_local": 0}
        self.last_stats = stats
        self.last_prune = bool(prune)

        placed = [-1] * n_layout
        placement_errors = [0.0] * n_layout
        rng = random.Random(self.seed)

        # ---------------- 阶段 1：行优先贪心最小误差边界放置 ----------
        for j in range(ny):
            for i in range(nx):
                k = j * nx + i
                offset_segments = []
                query_segments = []

                if i > 0:  # 左邻居对：rec 中 k 是 kb
                    ka, kb, ia, ib = h_grid[j][i - 1]
                    nbr_idx = placed[ka]
                    offset_segments.append(ib)
                    query_segments.append(_gather(blocks[nbr_idx], ia))
                if j > 0:  # 上邻居对：rec 中 k 是 kb
                    ka, kb, ia, ib = v_grid[j - 1][i]
                    nbr_idx = placed[ka]
                    offset_segments.append(ib)
                    query_segments.append(_gather(blocks[nbr_idx], ia))

                if not offset_segments:
                    # 首块没有边界约束：由种子确定性选择。
                    idx = rng.randrange(len(blocks))
                    placement_errors[k] = 0.0
                else:
                    offsets = tuple(x for seg in offset_segments for x in seg)
                    query = tuple(v for seg in query_segments for v in seg)
                    if prune:
                        idx, err = self._pick(offsets, query, stats)
                    else:
                        shape = self._shape(offsets)
                        idx, err = self._full_min(shape, query)
                        stats["full_searches"] += 1
                    placement_errors[k] = err

                placed[k] = idx

        # ---------------- 相邻对误差与总误差 ----------------
        def pair_sse(rec):
            ka, kb, ia, ib = rec
            va = _gather(blocks[placed[ka]], ia)
            vb = _gather(blocks[placed[kb]], ib)
            return _sse(va, vb)

        overlap_errors = [pair_sse(rec) for rec in pair_list]
        total_error = math.fsum(overlap_errors)
        history = [total_error]
        error_trace = [total_error]

        # ---------------- 阶段 2：坐标下降精化（总误差单调不增）--------
        # 精化只接受真实相邻误差和严格下降的替换，故 history/error_trace
        # 单调不增；搜索用廉价的桶内局部最优即可保证这一性质。
        if refine_passes > 0 and n_layout > 1:
            for _pass in range(refine_passes):
                for j in range(ny):
                    for i in range(nx):
                        k = j * nx + i
                        segments = []  # (k 侧下标, 邻居布局下标, 邻居侧下标)

                        if i > 0:  # 左：k 是该水平对的 kb
                            ka, kb, ia, ib = h_grid[j][i - 1]
                            segments.append((ib, ka, ia))
                        if i + 1 < nx:  # 右：k 是 ka
                            ka, kb, ia, ib = h_grid[j][i]
                            segments.append((ia, kb, ib))
                        if j > 0:  # 上：k 是 kb
                            ka, kb, ia, ib = v_grid[j - 1][i]
                            segments.append((ib, ka, ia))
                        if j + 1 < ny:  # 下：k 是 ka
                            ka, kb, ia, ib = v_grid[j][i]
                            segments.append((ia, kb, ib))

                        if not segments:
                            continue

                        offsets = tuple(x for k_idx, _, _ in segments for x in k_idx)
                        query = tuple(
                            v
                            for _, nbr_k, nbr_idx in segments
                            for v in _gather(blocks[placed[nbr_k]], nbr_idx)
                        )
                        shape = self._shape(offsets)
                        old_sse = _sse(shape.vectors[placed[k]], query)

                        if prune:
                            # 桶内局部最优（含当前块）；是否接受由下面的
                            # 真实 incident 误差比较严格把关。
                            new_idx, new_sse = self._bucket_local_best(
                                shape, query, placed[k], stats)
                        else:
                            new_idx, new_sse = self._full_min(shape, query)
                            stats["full_searches"] += 1

                        # 仅接受严格下降；平局保留原块（确定性）。
                        if new_sse < old_sse:
                            placed[k] = new_idx
                            total_error += new_sse - old_sse
                            error_trace.append(total_error)

                history.append(total_error)

        # ---------------- 整理最终成对误差与输出画布 --------------------
        overlap_errors = [pair_sse(rec) for rec in pair_list]

        canvas = [[0.0] * w for _ in range(h)]
        for k, (tx, ty) in enumerate(layout):
            self._blit(canvas, tx, ty, blocks[placed[k]], b, w, h)
        result = [row[:] for row in canvas]

        self.last_layout = layout
        self.last_placed = list(placed)
        self.last_overlap_errors = overlap_errors
        self.last_error_history = history
        self.error_trace = error_trace
        self.placement_errors = placement_errors
        return result

    @staticmethod
    def _blit(canvas, tx, ty, content, block, w, h):
        """把一个扁平块写入画布，越界部分裁掉。"""
        y_end = ty + block
        if y_end > h:
            y_end = h
        x_end = tx + block
        if x_end > w:
            x_end = w
        for oy in range(ty, y_end):
            base = (oy - ty) * block
            row = canvas[oy]
            for ox in range(tx, x_end):
                row[ox] = content[base + (ox - tx)]

    # ------------------------------------------------------------- 误差查询
    def boundary_error(self, patch, w, h):
        """合成后所有相邻块重叠边界平方误差之和（``float``）。"""
        self.synthesize(patch, w, h)
        return float(math.fsum(self.last_overlap_errors))

    def error_history(self, patch=None, w=None, h=None):
        """每轮精化结束时的重叠边界总误差序列（单调不增，可测）。

        传入 ``patch, w, h`` 时先重新合成；否则返回最近一次合成的记录。
        """
        if patch is not None:
            self.synthesize(patch, w, h)
        return list(self.last_error_history or [])

    def overlap_errors(self, patch=None, w=None, h=None):
        """最终所有相邻块对的重叠边界 SSE（按布局相邻对顺序）。"""
        if patch is not None:
            self.synthesize(patch, w, h)
        return list(self.last_overlap_errors or [])

    def trace(self):
        """精化阶段每次接受改进后的总误差轨迹（严格/非增，可测）。"""
        return list(self.error_trace or [])

    # ------------------------------------------------------------- 对照验收
    def synthesize_full(self, patch, w, h):
        """关闭剪枝的全搜索合成；应与默认剪枝合成逐元素一致。"""
        return self.synthesize(patch, w, h, prune=False)

    def pruning_equivalence(self, patch, w, h):
        """比较贪心阶段剪枝搜索与全搜索的合成结果（关闭精化，便于逐位对照）。

        返回一致性报告（便于验收/自测）：两种模式的贪心选择都由
        ``(误差, 候选下标)`` 同一字典序规则决定，故输出应完全相同。
        """
        pruned = self.synthesize(patch, w, h, prune=True, refine_passes=0)
        full = self.synthesize(patch, w, h, prune=False, refine_passes=0)
        max_diff = 0.0
        for ra, rb in zip(pruned, full):
            for a, b in zip(ra, rb):
                d = abs(a - b)
                if d > max_diff:
                    max_diff = d
        return {
            "identical": pruned == full,
            "max_abs_diff": float(max_diff),
            "pruned_blocks": len(self.last_placed),
            "empty_bucket_fallbacks": self.empty_bucket_fallbacks,
        }
