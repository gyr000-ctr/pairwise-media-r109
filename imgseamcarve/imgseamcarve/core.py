"""imgseamcarve：接缝裁剪（能量图 + 动态规划 + 增量更新），仅用标准库。

图像约定
--------
* 图像为 ``h x w`` 的二维序列（行优先），像素为有限实数（int/float）。
* 能量采用经典的“双梯度”定义（Avidan & Shamir）::

      E[i][j] = |I[i][j+1] - I[i][j-1]| + |I[i+1][j] - I[i-1][j]|

  越界邻居按复制边缘处理；宽或高为 1 时对应梯度项为 0。
* 接缝为一维列表 ``seam[row] = col``：每行恰好一个像素，相邻两行的列号
  之差不超过 1（八连通），结果确定。
* DP 求后缀最小代价，其最小接缝能量与暴力枚举（宽 <= 10）的最优值在
  浮点误差范围内一致（<= 1e-12）。

增量更新
--------
删除接缝 ``s`` 后，第 ``i`` 行中位置早于
``min(s[i-1], s[i], s[i+1]) - 1`` 的能量所依赖的全部像素都没有移动
（下标也不变），因此这部分能量原样复用；其后缀按局部 3x3 窗口用与
全量重算完全相同的公式与求和顺序重算。一次裁剪只重算受影响的像素，
更新结果与全量重算逐像素一致（实际为逐位相同，远优于 1e-6）。
"""

import math
from collections.abc import Sequence

__all__ = [
    "SeamCarve",
    "SeamError",
    "SeamCarveError",
    "SeamCarvingError",
    "InvalidImageError",
    "InvalidParameterError",
    "InvalidTargetWidthError",
    "InvalidWidthError",
    "TargetWidthError",
    "FLOAT_TOL",
]


#: 浮点比较容差（像素量级为 1 时相当于精确相等）。
FLOAT_TOL = 1e-12


# ---------------------------------------------------------------------------
# 错误类型：均继承 ValueError，同时彼此可区分
# ---------------------------------------------------------------------------

class SeamError(ValueError):
    """接缝裁剪的输入错误基类（同时是 ValueError）。"""


# 兼容可能使用的不同命名。
SeamCarveError = SeamError
SeamCarvingError = SeamError


class InvalidImageError(SeamError):
    """图像非法（空、锯齿、非数值、NaN/Inf 等）。"""


class InvalidParameterError(SeamError):
    """参数非法（如裁剪次数不是正整数）。"""


class InvalidTargetWidthError(SeamError):
    """目标宽度非法（大于原宽、不大于 0、或可裁剪次数超过宽-1）。"""


InvalidWidthError = InvalidTargetWidthError
TargetWidthError = InvalidTargetWidthError


# ---------------------------------------------------------------------------
# 校验
# ---------------------------------------------------------------------------

def _is_number(v):
    # bool 是 int 的子类，但不是合法的图像像素数值。
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _validate_image(image):
    """校验图像；返回 ``(h, w, rows)``，``rows`` 为 float 元组的元组。"""
    if isinstance(image, (str, bytes, bytearray)) or not isinstance(image, Sequence):
        raise InvalidImageError("image must be a sequence of rows")
    h = len(image)
    if h == 0:
        raise InvalidImageError("image must not be empty")
    w = None
    rows = []
    for i in range(h):
        row = image[i]
        if isinstance(row, (str, bytes, bytearray)) or not isinstance(row, Sequence):
            raise InvalidImageError("row %d is not a sequence" % i)
        row_w = len(row)
        if w is None:
            w = row_w
            if w == 0:
                raise InvalidImageError("image rows must not be empty")
        elif row_w != w:
            raise InvalidImageError(
                "ragged image: row %d has %d pixels, expected %d"
                % (i, row_w, w)
            )
        vals = []
        append = vals.append
        for j in range(w):
            v = row[j]
            if not _is_number(v):
                raise InvalidImageError(
                    "pixel (%d, %d) is not a number" % (i, j))
            fv = float(v)
            if not math.isfinite(fv):
                raise InvalidImageError(
                    "pixel (%d, %d) is not finite" % (i, j))
            append(fv)
        rows.append(tuple(vals))
    return h, w, tuple(rows)


def _validate_count(n):
    if isinstance(n, bool) or not isinstance(n, int):
        raise InvalidParameterError("carve count must be a positive integer")
    return n


# ---------------------------------------------------------------------------
# 能量图
# ---------------------------------------------------------------------------

def _full_energy(rows, h, w):
    """整幅图像的能量图（行优先的 list[list[float]]），O(h*w)。"""
    # 每个像素左右邻居的下标（复制边缘）。
    left = [0]
    left.extend(range(w - 1))
    right = list(range(1, w))
    right.append(w - 1)

    energy = []
    for i in range(h):
        row = rows[i]
        up = rows[i - 1] if i > 0 else row
        down = rows[i + 1] if i + 1 < h else row
        e = [0.0] * w
        if w == 1:
            # 水平梯度恒为 0；单列时垂直项由下面的循环累加。
            if h > 1:
                g = down[0] - up[0]
                e[0] = -g if g < 0.0 else g
            energy.append(e)
            continue
        # 水平梯度先行，垂直梯度累加（与 _pixel_energy 完全相同的求和
        # 顺序，保证增量更新与全量重算逐位一致）。
        for c in range(w):
            g = row[right[c]] - row[left[c]]
            e[c] = -g if g < 0.0 else g
        if h > 1:
            for c in range(w):
                g = down[c] - up[c]
                if g < 0.0:
                    g = -g
                e[c] += g
        energy.append(e)
    return energy


def _pixel_energy(rows, h, w, i, c):
    """单个像素的能量，使用与全量重算相同的局部窗口与求和顺序。"""
    row = rows[i]
    if w > 1:
        l = c - 1 if c > 0 else c
        r = c + 1 if c < w - 1 else c
        gx = row[r] - row[l]
        if gx < 0.0:
            gx = -gx
    else:
        gx = 0.0
    if h > 1:
        up = rows[i - 1][c] if i > 0 else row[c]
        down = rows[i + 1][c] if i + 1 < h else row[c]
        gy = down - up
        if gy < 0.0:
            gy = -gy
    else:
        gy = 0.0
    return gx + gy


# ---------------------------------------------------------------------------
# 动态规划：后缀最小能量 + 从顶部贪心回溯
# ---------------------------------------------------------------------------

def _suffix_costs(energy, h, w):
    """``costs[i][j]`` = 从 ``(i, j)`` 到底部的最小接缝能量（含自身能量）。"""
    costs = [None] * h
    last = list(energy[h - 1])
    costs[h - 1] = last
    for i in range(h - 2, -1, -1):
        nxt = costs[i + 1]
        ei = energy[i]
        if w == 1:
            costs[i] = [ei[0] + nxt[0]]
            continue
        # 每列取三个可达下方位置（j-1, j, j+1）的最小值；边界用 inf
        # 哨兵排除越界项。
        row_cost = [0.0] * w
        for j in range(w):
            if j == 0:
                m = nxt[0] if nxt[0] <= nxt[1] else nxt[1]
            elif j == w - 1:
                m = nxt[w - 2] if nxt[w - 2] <= nxt[w - 1] else nxt[w - 1]
            else:
                a = nxt[j - 1]
                b = nxt[j]
                c = nxt[j + 1]
                m = a if a <= b else b
                if c < m:
                    m = c
            row_cost[j] = ei[j] + m
        costs[i] = row_cost
    return costs


def _min_seam_from_costs(costs, h, w):
    """由后缀代价重建一条最小能量接缝（每行一个列号，八连通，结果确定）。

    平局规则（仅在能量完全相同时影响路径选择，不影响最优能量）：顶行取
    代价最小且列号最左的起点；之后在可达的 ``{c-1, c, c+1}`` 中取后缀
    代价最小者，严格小于才替换，因此并列时优先保持当前列（直行），
    其次才向左、向右，输出完全确定。
    """
    top = costs[0]
    best = 0
    best_value = top[0]
    # 严格小于：并列时保留更小的列号，顶部起点取最左最优列。
    for j in range(1, w):
        v = top[j]
        if v < best_value:
            best = j
            best_value = v
    seam = [best]
    for i in range(1, h):
        c = seam[-1]
        nxt = costs[i]
        best = c
        best_value = nxt[c]
        # 考察顺序 c -> c-1 -> c+1，严格小于才替换：并列时优先直行。
        if c > 0:
            v = nxt[c - 1]
            if v < best_value:
                best, best_value = c - 1, v
        if c + 1 < w:
            v = nxt[c + 1]
            if v < best_value:
                best, best_value = c + 1, v
        seam.append(best)
    return seam


def _find_min_seam(energy, h, w):
    if h == 0 or w == 0:
        return []
    if w == 1:
        return [0] * h
    costs = _suffix_costs(energy, h, w)
    return _min_seam_from_costs(costs, h, w)


# ---------------------------------------------------------------------------
# 接缝删除与增量能量更新
# ---------------------------------------------------------------------------

def _remove_seam(rows, seam, h, w):
    """删除接缝并返回新图像（宽 w-1），元素仍为 float。"""
    return tuple(
        rows[i][:seam[i]] + rows[i][seam[i] + 1:]
        for i in range(h)
    )


def _update_energy(energy, new_rows, seam, h, w):
    """增量更新能量图：前缀复用，后缀按局部窗口重算，返回新能量图。

    新图宽为 ``w - 1``。第 i 行最早在
    ``lo = min(seam[i-1], seam[i], seam[i+1]) - 1`` 处可能受影响；
    ``[0, lo)`` 的能量窗口内所有像素与旧图同位置同值，故直接复用旧
    能量，``[lo, w-1)`` 逐像素重算。
    """
    nw = w - 1
    out_rows = []
    for i in range(h):
        j = seam[i]
        lo = j
        if i > 0 and seam[i - 1] < lo:
            lo = seam[i - 1]
        if i + 1 < h and seam[i + 1] < lo:
            lo = seam[i + 1]
        lo -= 1
        if lo < 0:
            lo = 0
        if lo > nw:
            lo = nw

        old = energy[i]
        out = old[:lo]
        if nw == 1:
            # 只剩一列：水平项为 0；垂直项与全量重算一致地单独计算。
            out.append(_pixel_energy(new_rows, h, nw, i, 0))
        else:
            for c in range(lo, nw):
                out.append(_pixel_energy(new_rows, h, nw, i, c))
        out_rows.append(out)
    return out_rows


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------

class SeamCarve:
    """对一幅图像反复删除最小能量（纵向）接缝。

    实例持有当前图像与对应的能量图；每次 :meth:`carve` 都在当前状态上
    增量推进，返回裁剪后的新图像（不修改构造时传入的原始数据）。
    """

    def __init__(self, image):
        h, w, rows = _validate_image(image)
        self.h = h
        self.w = w
        self.rows = rows
        self.energy_map = _full_energy(rows, h, w)

    # -- 基本信息 ---------------------------------------------------------

    @property
    def width(self):
        """当前图像宽度（列数）。"""
        return self.w

    @property
    def height(self):
        """当前图像高度（行数）。"""
        return self.h

    @property
    def image(self):
        """当前图像的深拷贝（``h x w`` 的 float 列表）。"""
        return self.to_list()

    def to_list(self):
        """当前图像的深拷贝（元素为 Python float）。"""
        return [list(r) for r in self.rows]

    # -- 能量与接缝 -------------------------------------------------------

    def energy(self):
        """当前能量图的深拷贝（``h x w`` 的 float 列表）。"""
        return [list(r) for r in self.energy_map]

    def seam_energy(self, seam=None):
        """接缝的总能量；不给 ``seam`` 时使用当前最小接缝。"""
        if seam is None:
            seam = self.seam()
        if isinstance(seam, (str, bytes, bytearray)) or not isinstance(seam, Sequence):
            raise InvalidParameterError("seam must be a sequence of columns")
        if len(seam) != self.h:
            raise InvalidParameterError(
                "seam must have one entry per row (got %d, expected %d)"
                % (len(seam), self.h))
        total = 0.0
        emap = self.energy_map
        for i in range(self.h):
            j = seam[i]
            if isinstance(j, bool) or not isinstance(j, int):
                raise InvalidParameterError("seam column must be an int")
            if not (0 <= j < self.w):
                raise InvalidParameterError(
                    "seam column %d out of range [0, %d)" % (j, self.w))
            total += emap[i][j]
        return total

    def seam(self):
        """当前图像的最小能量接缝。

        返回长度为 ``h`` 的 ``list[int]``，``seam[i]`` 是第 ``i`` 行被
        删除的列号；相邻行之差 <= 1（八连通），每行恰好一个像素。
        """
        return _find_min_seam(self.energy_map, self.h, self.w)

    # -- 裁剪 -------------------------------------------------------------

    def _carve_once(self):
        seam = _find_min_seam(self.energy_map, self.h, self.w)
        old_rows = self.rows
        old_energy = self.energy_map
        new_rows = _remove_seam(old_rows, seam, self.h, self.w)
        new_energy = _update_energy(old_energy, new_rows, seam, self.h, self.w)
        self.rows = new_rows
        self.energy_map = new_energy
        self.w -= 1
        return seam

    def carve(self, n):
        """连续删除 ``n`` 条最小能量接缝，返回裁剪后的图像。

        返回 ``h x (w - n)`` 的 float 列表。``n`` 必须是正整数且
        ``n <= w - 1``（结果宽度至少为 1）；非法目标宽度抛出
        :class:`InvalidTargetWidthError`（亦是 ``ValueError``）。
        """
        n = _validate_count(n)
        if n <= 0:
            raise InvalidParameterError("carve count must be a positive integer")
        if n > self.w - 1:
            raise InvalidTargetWidthError(
                "target width %d is invalid (current width %d, carve %d; "
                "width must stay >= 1)" % (self.w - n, self.w, n))
        for _ in range(n):
            self._carve_once()
        return self.to_list()

    def carve_to(self, target_width):
        """裁剪到目标宽度 ``target_width``，返回裁剪后的图像。

        目标宽度大于当前宽度（或 <= 0、非整数）时抛出可区分的异常。
        目标宽度等于当前宽度时返回当前图像的拷贝（无操作）。
        """
        if isinstance(target_width, bool) or not isinstance(target_width, int):
            raise InvalidParameterError("target width must be an integer")
        if target_width > self.w:
            raise InvalidTargetWidthError(
                "target width %d is greater than image width %d"
                % (target_width, self.w))
        if target_width <= 0:
            raise InvalidTargetWidthError(
                "target width must be positive, got %d" % target_width)
        if target_width == self.w:
            return self.to_list()
        return self.carve(self.w - target_width)

    #: 语义别名。
    carve_to_width = carve_to
    resize = carve_to
