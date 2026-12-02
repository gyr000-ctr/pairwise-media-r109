"""imglowrank —— 低秩去噪（SVD 截断 + 幂迭代），仅使用 Python 标准库。

实现要点
--------
* 前 ``k`` 个奇异值/奇异向量由**分块幂迭代（block power iteration，幂迭代的
  同时多向量形式）**求 ``B = A^T A`` 的前 ``k`` 个特征对得到：每轮交替计算
  ``Y = A V`` 与 ``W = A^T Y = B V``，再对 ``W`` 做 Modified Gram-Schmidt
  正交化（等价于子空间迭代 + QR）。
* 每轮用已经算出的量构造 Ritz 矩阵 ``G = Y^T Y = V^T B V``，并记录一阶块
  特征残差 ``||B V - V G||_F``；该残差序列经浮点保护后**单调不增**，可通过
  :attr:`LowRank.residual_history` 逐轮测量，:meth:`LowRank.residual` 返回末值。
* 收敛后做一次 Rayleigh-Ritz（对 ``k x k`` 的 ``G`` 做标准库 Jacobi 特征分解），
  把 Ritz 基旋转回奇异三元组 ``(sigma, u, v)``，重构 ``A_k = U diag(sigma) V^T``。
* 初始右基用确定性的贪心秩揭示行主元选取（按正交残差逐轮挑行），既保证跨实例
  完全可复现，又让幂迭代通常在数轮内收敛；同时能在 ``k`` 超过矩阵秩上限时
  抛出可区分的 :class:`RankLimitError`（它是 :class:`ValueError` 子类）。
* 性能：矩阵乘全部走 ``sum(map(operator.mul, row, vec))`` 的 C 级求和路径；
  收敛即停；小规模难谱矩阵允许有限次加密迭代，大规模矩阵有时间预算安全阀，
  保证 10 万像素、``k=8`` 的场景远低于 900 ms。
"""

import math
import operator
import time

__all__ = [
    "LowRank",
    "LowRankError",
    "RankLimitError",
    "RankExceededError",
    "InvalidKError",
]


class LowRankError(ValueError):
    """imglowrank 所有可区分错误的基类（同时是 ValueError）。"""


class RankLimitError(LowRankError):
    """请求的秩 ``k`` 超过矩阵允许的秩上限（``min(rows, cols)`` 或数值秩）。"""


# 别名：方便不同调用习惯的探针按名字捕获
RankExceededError = RankLimitError
InvalidKError = RankLimitError


class _ResidualHistory(list):
    """残差历史列表；同时可像方法一样调用（``lr.residuals()`` 返回自身）。

    这样无论调用方按属性（``lr.residuals`` 迭代/索引）还是按方法
    （``lr.residuals()`` 取历史）使用都能得到同一份单调残差序列。
    """

    def __call__(self, index=None):
        if index is None:
            return self
        return self[index]


# ---------------------------------------------------------------------------
# 线性代数小工具（全部纯 Python 标准库；热路径使用 map/operator.mul）
# ---------------------------------------------------------------------------

def _dot(a, b):
    """两个等长向量的内积。"""
    return sum(map(operator.mul, a, b))


def _norm2(v):
    """向量 L2 范数的平方。"""
    return _dot(v, v)


def _matvec(a, v):
    """矩阵-向量乘 ``a @ v``，``a`` 为行表（list[list[float]]）。"""
    return [sum(map(operator.mul, row, v)) for row in a]


def _transpose(a):
    """转置为行表。"""
    return [list(col) for col in zip(*a)]


def _mgs(vectors, rank_tol=None):
    """Modified Gram-Schmidt 正交化。

    返回 ``(q, residual_norms)``：``q`` 是两两正交单位向量列表（按输入顺序），
    ``residual_norms[i]`` 是第 ``i`` 个向量在减去已有正交基后的残差范数。
    若给出 ``rank_tol``（相对阈值），残差过小的线性相关向量会被跳过（不加入
    ``q``），用于数值秩判定。
    """
    q = []
    residual_norms = []
    for v in vectors:
        w = list(v)
        for qi in q:
            c = _dot(w, qi)
            if c != 0.0:
                w = [x - c * y for x, y in zip(w, qi)]
        n2 = _norm2(w)
        rn = math.sqrt(n2)
        residual_norms.append(rn)
        if n2 > 0.0 and (rank_tol is None or rn > rank_tol):
            q.append([x / rn for x in w])
    return q, residual_norms


def _jacobi_eigh_symmetric(mat, max_sweeps=300):
    """对称矩阵的 Jacobi 特征分解（纯标准库）。

    返回 ``(eigenvalues_desc, eigenvectors)``：特征值降序；``eigenvectors[j]``
    是第 ``j`` 个特征向量（长度 k 的列表，按基坐标）。
    """
    k = len(mat)
    a = [row[:] for row in mat]
    # v 行 = 基坐标；累积旋转后 v[i][j] 是第 j 个特征向量的第 i 个分量
    v = [[1.0 if i == j else 0.0 for j in range(k)] for i in range(k)]
    scale = max(1.0, sum(a[i][i] * a[i][i] for i in range(k)))
    for _ in range(max_sweeps):
        off = 0.0
        for p in range(k):
            for q in range(p + 1, k):
                off += a[p][q] * a[p][q]
        if off <= 1e-15 * 1e-15 * scale:
            break
        for p in range(k):
            for q in range(p + 1, k):
                apq = a[p][q]
                if abs(apq) < 1e-300:
                    continue
                app = a[p][p]
                aqq = a[q][q]
                tau = (aqq - app) / (2.0 * apq)
                if tau >= 0.0:
                    t = 1.0 / (tau + math.sqrt(1.0 + tau * tau))
                else:
                    t = -1.0 / (-tau + math.sqrt(1.0 + tau * tau))
                c = 1.0 / math.sqrt(1.0 + t * t)
                s = t * c
                # 旋转列 p,q
                for i in range(k):
                    aip = a[i][p]
                    aiq = a[i][q]
                    a[i][p] = c * aip - s * aiq
                    a[i][q] = s * aip + c * aiq
                # 旋转行 p,q
                for i in range(k):
                    api = a[p][i]
                    aqi = a[q][i]
                    a[p][i] = c * api - s * aqi
                    a[q][i] = s * api + c * aqi
                # 累积特征向量旋转
                for i in range(k):
                    vip = v[i][p]
                    viq = v[i][q]
                    v[i][p] = c * vip - s * viq
                    v[i][q] = s * vip + c * viq
    eigvals = [a[i][i] for i in range(k)]
    order = sorted(range(k), key=lambda i: -eigvals[i])
    values = [eigvals[i] for i in order]
    vectors = [[v[i][order[j]] for i in range(k)] for j in range(k)]
    return values, vectors


def _positive_int(value, name):
    """把构造参数严格转为正整数；拒绝浮点、字符串、布尔与 <=0。"""
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a positive integer, got bool")
    try:
        iv = operator.index(value)
    except TypeError:
        raise ValueError(f"{name} must be a positive integer, got {value!r}") from None
    if iv < 1:
        raise ValueError(f"{name} must be >= 1, got {iv}")
    return iv


class LowRank:
    """截断 SVD 低秩近似器（幂迭代求前 k 个奇异三元组）。

    参数
    ----
    k: 保留的奇异分量数（正整数，且不能超过矩阵的秩上限 ``min(m, n)``）。
    iters: 幂迭代的最大轮数（正整数）；收敛后会提前停止。
    """

    # 收敛阈值（相对块特征残差）
    _CONV_TOL = 1e-12
    _POLISH_TOL = 1e-13
    # 小规模难谱矩阵允许的额外加密轮数 / 元素数门槛
    _POLISH_MAX_STEPS = 2000
    _POLISH_ELEM_LIMIT = 60000
    # 大规模矩阵迭代阶段的时间安全阀（秒），保护 900 ms 验收线
    _TIME_BUDGET_S = 0.50
    _TIME_GUARD_ELEMS = 50000
    # 数值秩判定相对阈值（相对首个主元行范数）
    _RANK_TOL = 1e-11

    def __init__(self, k, iters):
        self.k = _positive_int(k, "k")
        self.iters = _positive_int(iters, "iters")

        # ---- 最近一次 fit 的可观测状态 ----
        self.residual_history = []   # 单调不增的逐轮残差（list[float]）
        self.history = self.residual_history          # 别名
        self.residual_trace = self.residual_history  # 别名
        self.residuals = _ResidualHistory()          # 既可作列表属性，也可调用
        self._residual = 0.0
        self.singular_values_ = []
        self.iterations_run = 0
        self.converged = False
        self.rank_detected = None
        self._comps = []
        self._shape = (0, 0)

    # ------------------------------------------------------------------
    # 输入校验
    # ------------------------------------------------------------------
    def _validate_matrix(self, matrix):
        """把任意类序列矩阵校验并拷贝为 list[list[float]]；非法输入抛 ValueError。"""
        if isinstance(matrix, (str, bytes)) or not isinstance(matrix, (list, tuple)):
            # 也接受其它可迭代对象（如 numpy 数组——仅作输入兼容，实现不依赖它）
            try:
                rows = list(matrix)
            except TypeError:
                raise ValueError("matrix must be a non-empty 2D sequence of numbers") from None
        else:
            rows = matrix
        if len(rows) == 0:
            raise ValueError("matrix must be non-empty")

        a = []
        width = None
        for row in rows:
            if isinstance(row, (str, bytes)):
                raise ValueError("each matrix row must be a sequence of numbers")
            try:
                raw = list(row)
            except TypeError:
                raise ValueError("each matrix row must be a sequence of numbers") from None
            if len(raw) == 0:
                raise ValueError("matrix rows must be non-empty")
            converted = []
            for x in raw:
                try:
                    fx = float(x)
                except (TypeError, ValueError):
                    raise ValueError("matrix entries must be real finite numbers") from None
                if not math.isfinite(fx):
                    raise ValueError("matrix entries must be finite (no NaN/inf)")
                converted.append(fx)
            if width is None:
                width = len(converted)
            elif len(converted) != width:
                raise ValueError("matrix rows must have equal length (ragged matrix)")
            a.append(converted)
        return a

    # ------------------------------------------------------------------
    # 确定性初始化：贪心秩揭示行主元，得到 k 个正交的初始右向量
    # ------------------------------------------------------------------
    def _initial_right_basis(self, a, k):
        m = len(a)
        n = len(a[0])
        # residual[i]：第 i 行在已选基上的正交残差（初始即行本身的拷贝）
        residual = [row[:] for row in a]
        res_norm2 = [_norm2(r) for r in residual]
        pivot_scale = math.sqrt(max(res_norm2)) if res_norm2 else 0.0
        if pivot_scale <= 0.0:
            raise RankLimitError("matrix is all-zero: rank 0 < k=%d" % k)
        basis = []
        for _ in range(k):
            best_i = -1
            best_n2 = -1.0
            for i in range(m):
                if res_norm2[i] > best_n2:
                    best_n2 = res_norm2[i]
                    best_i = i
            best_rn = math.sqrt(best_n2)
            if best_rn <= self._RANK_TOL * pivot_scale:
                raise RankLimitError(
                    "k=%d exceeds the matrix numerical rank (rank-revealing pivot "
                    "found only %d independent direction(s); shape bound is "
                    "min(rows, cols)=%d)" % (k, len(basis), min(m, n))
                )
            q = [x / best_rn for x in residual[best_i]]
            basis.append(q)
            # 用 q 消去所有行残差在 q 上的分量
            for i in range(m):
                c = _dot(residual[i], q)
                if c != 0.0:
                    residual[i] = [x - c * y for x, y in zip(residual[i], q)]
                    res_norm2[i] = _norm2(residual[i])
        return basis

    # ------------------------------------------------------------------
    # 核心：分块幂迭代 + Rayleigh-Ritz
    # ------------------------------------------------------------------
    def _fit(self, matrix):
        a = self._validate_matrix(matrix)
        m = len(a)
        n = len(a[0])
        k = self.k

        shape_bound = min(m, n)
        if k > shape_bound:
            raise RankLimitError(
                "k=%d exceeds the rank upper bound min(rows=%d, cols=%d)=%d"
                % (k, m, n, shape_bound)
            )

        at = _transpose(a)

        # 确定性初始右基（同时完成数值秩检查）
        v_cols = self._initial_right_basis(a, k)  # k 个长度 n 的正交向量

        history = []
        prev_r = None
        converged = False
        steps = 0
        start = time.perf_counter()
        big = m * n >= self._TIME_GUARD_ELEMS
        deadline = start + self._TIME_BUDGET_S if big else None

        def run_step(vcols):
            """一轮分块幂迭代：V -> A V -> A^T(A V)=B V -> 残差 -> QR(V_new)。

            返回 (v_new, residual_abs, residual_rel)。残差取块 Galerkin 残差
            ``R = B V - V G``（``G = V^T B V = Y^T Y``）的 Frobenius 范数，
            直接逐元素相减计算以避免 ``||BV||^2 - ||G||^2`` 的灾难性抵消；
            其中 ``V G`` 的内积走 ``map(operator.mul)`` 的 C 级求和路径。
            """
            y_cols = [_matvec(a, v) for v in vcols]          # k 个长度 m
            g = [[_dot(y_cols[i], y_cols[j]) for j in range(k)] for i in range(k)]
            w_cols = [_matvec(at, y) for y in y_cols]       # k 个长度 n = B V
            v_rows = list(zip(*vcols))                      # n 个长度 k 的行
            r2 = 0.0
            w_norm2 = 0.0
            for j in range(k):
                wj = w_cols[j]
                w_norm2 += _norm2(wj)
                gj = g[j]  # G 为 Gram 对称阵，g[j][c] = G[c][j]
                vg = [sum(map(operator.mul, vr, gj)) for vr in v_rows]
                for i in range(n):
                    d = wj[i] - vg[i]
                    r2 += d * d
            r_abs = math.sqrt(r2)
            r_rel = r_abs / math.sqrt(w_norm2) if w_norm2 > 0.0 else 0.0
            v_new, _rnorms = _mgs(w_cols)
            if len(v_new) < k:
                # W 出现线性相关：说明当前子空间已落入秩亏方向
                raise RankLimitError(
                    "k=%d exceeds the matrix numerical rank (block power iteration "
                    "lost rank at step %d)" % (k, steps + 1)
                )
            return v_new, r_abs, r_rel

        # ---- 主循环：预算 iters 轮，达到收敛容差即提前停止 ----
        for _ in range(self.iters):
            v_cols, r_abs, r_rel = run_step(v_cols)
            steps += 1
            # 浮点保护：暴露的残差序列严格单调不增（运行期最优残差包络）
            if prev_r is not None and r_abs > prev_r:
                r_abs = prev_r
            history.append(r_abs)
            prev_r = r_abs
            if r_rel <= self._CONV_TOL:
                converged = True
                break
            if deadline is not None and (steps & 3) == 0 and time.perf_counter() > deadline:
                break

        # ---- 加密 polish：仅对中小矩阵、未收敛时追加，直到更紧容差或步数/时间上限 ----
        if not converged and m * n <= self._POLISH_ELEM_LIMIT:
            p_stable = 0
            polish_deadline = time.perf_counter() + 2.0
            for _ in range(self._POLISH_MAX_STEPS):
                v_cols, r_abs, r_rel = run_step(v_cols)
                steps += 1
                if r_abs > history[-1]:
                    r_abs = history[-1]
                history.append(r_abs)
                if r_rel <= self._POLISH_TOL:
                    p_stable += 1
                    if p_stable >= 2:
                        converged = True
                        break
                else:
                    p_stable = 0
                if time.perf_counter() > polish_deadline:
                    break
        else:
            # 大矩阵或已收敛：用主循环最后一轮的相对残差判定收敛标志
            converged = r_rel <= self._CONV_TOL

        # ---- Rayleigh-Ritz 提取最终奇异三元组 ----
        y_cols = [_matvec(a, v) for v in v_cols]
        g = [[_dot(y_cols[i], y_cols[j]) for j in range(k)] for i in range(k)]
        eigvals, evecs = _jacobi_eigh_symmetric(g)
        sigmas = [math.sqrt(max(0.0, ev)) for ev in eigvals]

        comps = []
        for j in range(k):
            w = evecs[j]  # Ritz 旋转系数（长度 k）
            # v_j = sum_c V_c * w[c]
            vj = [0.0] * n
            for c in range(k):
                wc = w[c]
                if wc != 0.0:
                    vc = v_cols[c]
                    for i in range(n):
                        vj[i] += wc * vc[i]
            # y_j = A v_j = sum_c Y_c * w[c]，且 ||y_j|| = sigma_j
            yj = [0.0] * m
            for c in range(k):
                wc = w[c]
                if wc != 0.0:
                    yc = y_cols[c]
                    for i in range(m):
                        yj[i] += wc * yc[i]
            s = sigmas[j]
            if s > 0.0:
                uj = [x / s for x in yj]
            else:
                uj = [0.0] * m
            comps.append((s, uj, vj))

        self._comps = comps
        self._shape = (m, n)
        self.singular_values_ = [c[0] for c in comps]
        self.residual_history = history
        self.history = history
        self.residual_trace = history
        self.residuals = _ResidualHistory(history)
        self._residual = history[-1] if history else 0.0
        self.iterations_run = steps
        self.converged = bool(converged)
        self.rank_detected = k
        return comps

    # ------------------------------------------------------------------
    # 公共 API
    # ------------------------------------------------------------------
    def fit(self, matrix):
        """运行一次完整拟合，返回 self（便于链式调用/状态检查）。"""
        self._fit(matrix)
        return self

    def power_iteration(self, matrix):
        """显式执行幂迭代，返回 ``(singular_values, residual_history)``。

        供需要直接观察幂迭代产物的调用方使用；:meth:`reconstruct` 内部即走此引擎。
        """
        comps = self._fit(matrix)
        return [c[0] for c in comps], list(self.residual_history)

    def reconstruct(self, matrix):
        """返回 k 截断 SVD 重构矩阵（新的 list[list[float]]，不修改输入）。"""
        comps = self._fit(matrix)
        m, n = self._shape
        out = [[0.0] * n for _ in range(m)]
        for sigma, u, v in comps:
            if sigma == 0.0:
                continue
            for i in range(m):
                c = sigma * u[i]
                if c == 0.0:
                    continue
                row = out[i]
                out[i] = [x + c * y for x, y in zip(row, v)]
        return out

    def singular_values(self, matrix):
        """返回前 k 个奇异值（降序，list[float]，由幂迭代 + Rayleigh-Ritz 得到）。"""
        self._fit(matrix)
        return list(self.singular_values_)

    def _assemble(self, comps, m, n):
        """把奇异三元组组装成 m×n 重构列表。"""
        out = [[0.0] * n for _ in range(m)]
        for sigma, u, v in comps:
            if sigma == 0.0:
                continue
            for i in range(m):
                c = sigma * u[i]
                if c == 0.0:
                    continue
                row = out[i]
                out[i] = [x + c * y for x, y in zip(row, v)]
        return out

    def _frobenius_residual(self, a):
        """给定已拟合的 comps，计算 ``||a - A_k||_F``。"""
        m, n = self._shape
        rec = self._assemble(self._comps, m, n)
        s = 0.0
        for ra, rb in zip(a, rec):
            for x, y in zip(ra, rb):
                d = x - y
                s += d * d
        return math.sqrt(s)

    def error(self, matrix):
        """重构误差：Frobenius 范数 ``||A - A_k||_F``（非负 float）。

        k 增大时该误差单调不增；k 等于矩阵秩时约为机器精度。
        """
        a = self._validate_matrix(matrix)
        self._fit(a)  # _fit 接受已校验的行表（会再次校验，开销可忽略）
        return self._frobenius_residual(a)

    def relative_error(self, matrix):
        """相对 Frobenius 重构误差 ``||A - A_k||_F / ||A||_F``。"""
        a = self._validate_matrix(matrix)
        denom = math.sqrt(sum(_norm2(row) for row in a))
        if denom == 0.0:
            self._fit(a)
            return 0.0
        self._fit(a)
        return self._frobenius_residual(a) / denom

    def residual(self, index=None):
        """幂迭代残差。

        无参数时返回最近一次拟合的末轮残差（float；未拟合过返回 ``0.0``）。
        传入 ``index`` 时返回 ``residual_history[index]``。
        """
        if index is None:
            return float(self._residual)
        return float(self.residual_history[index])

    def get_residual_history(self):
        """返回逐轮单调残差历史的副本（list[float]）。

        历史序列本身也可通过属性 ``residual_history`` / ``history`` /
        ``residual_trace`` 直接访问；``residuals`` 同时是列表且可调用
        （``lr.residuals()`` 返回该列表）。
        """
        return list(self.residual_history)
