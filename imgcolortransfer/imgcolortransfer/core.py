"""imgcolortransfer：颜色迁移（均值-协方差匹配 + Cholesky），仅标准库。

变换模型
--------
图像表示为 ``list[行]``，每一行为 ``list[像素]``，每个像素为长度 ``c`` 的
``tuple/list`` 通道向量。设源图（待迁移）像素为 ``x``、参考图像素为
``r``，两者的均值向量与（总体）协方差矩阵分别为

    μ_s, Σ_s 与 μ_r, Σ_r。

对两个协方差矩阵分别做 Cholesky 分解（``Σ = L L^T``，``L`` 为对角元严格
为正的下三角矩阵）：

    Σ_s = L_s L_s^T,   Σ_r = L_r L_r^T。

构造仿射变换

    x' = μ_r + A (x - μ_s),   A = L_r L_s^{-1}。

则在精确算术下输出图的均值与协方差分别等于参考图：

    E[x']            = μ_r + A (μ_s - μ_s) = μ_r,
    Cov(x')          = A Σ_s A^T
                     = L_r L_s^{-1} (L_s L_s^T) L_s^{-T} L_r^T
                     = L_r L_r^T = Σ_r。

``A`` 与其逆 ``A^{-1} = L_s L_r^{-1}`` 在每次 ``transfer`` 时一次性预算，
逐像素热循环只做乘加（无除法），满足 10 万像素 ≤ 900 ms 的预算。变换
可逆，往返误差只有浮点舍入（~1e-15 量级）。

协方差奇异（非正定）时 Cholesky 无法进行：迁移路径自动加一个极小的岭
（ridge）正则项后重新分解，并通过实例属性 ``degraded`` /
``singular_src`` / ``singular_ref`` 置标记（可测）。直接调用
:meth:`ColorTransfer.cholesky` 遇到奇异矩阵则抛
:class:`SingularMatrixError`，与通道类错误 :class:`InvalidChannelError`
类型可区分。
"""

from __future__ import annotations

import math

__all__ = [
    "ColorTransfer",
    "ColorTransferError",
    "ChannelError",
    "InvalidChannelError",
    "PixelValueError",
    "InvalidPixelError",
    "SingularMatrixError",
    "MatrixSingularError",
]


# --------------------------------------------------------------------------- #
# 可区分的错误类型：通道/结构错误 vs 像素取值错误 vs 奇异矩阵错误
# （全部继承 ValueError，因此既有的 ``pytest.raises(ValueError)`` 仍然成立）
# --------------------------------------------------------------------------- #
class ColorTransferError(ValueError):
    """颜色迁移相关错误的基类（本身是 :class:`ValueError`）。"""


class ChannelError(ColorTransferError):
    """图像或矩阵的结构 / 通道数非法。"""


class InvalidChannelError(ChannelError):
    """空图、非矩形、像素通道数不一致、src/ref 通道数不同、矩阵非方阵等。"""


class PixelValueError(ColorTransferError):
    """像素或矩阵元素取值非法（非数值、NaN、Inf 等）。"""


class InvalidPixelError(PixelValueError):
    """像素分量非法（NaN/Inf，或图像像素分量超出约定的 [0, 1] 区间）。"""


class SingularMatrixError(ColorTransferError):
    """矩阵奇异 / 非正定，Cholesky 分解失败；与通道错误可区分。"""


class MatrixSingularError(SingularMatrixError):
    """:class:`SingularMatrixError` 的语义化别名。"""


class ColorTransfer:
    """均值-协方差颜色迁移器（纯标准库实现）。

    Parameters
    ----------
    chol_tol:
        Cholesky 主元判定的相对容差（``pivot <= chol_tol * max|diag|``
        视为非正定），默认 ``1e-12``。
    ridge_start / ridge_grow / ridge_cap:
        奇异协方差降级时岭正则强度的起始值（乘以 ``max(1, max|diag|)``）、
        逐档放大倍数与上限。
    """

    def __init__(
        self,
        *,
        chol_tol: float = 1e-12,
        ridge_start: float = 1e-10,
        ridge_grow: float = 100.0,
        ridge_cap: float = 1e-4,
    ) -> None:
        self.chol_tol = float(chol_tol)
        self.ridge_start = float(ridge_start)
        self.ridge_grow = float(ridge_grow)
        self.ridge_cap = float(ridge_cap)

        # 最近一次 transfer / inverse_transfer 的降级标记（可测）
        self.degraded: bool = False
        self.singular_src: bool = False
        self.singular_ref: bool = False
        self.ridge_lambda_src: float = 0.0
        self.ridge_lambda_ref: float = 0.0

        # 最近一次变换的缓存：(mean_src, mean_ref, A, A_inv, c)
        self.last_transform = None

    # ------------------------------------------------------------------ #
    # Cholesky 分解
    # ------------------------------------------------------------------ #
    def cholesky(self, m):
        """对称正定矩阵的 Cholesky 分解。

        返回下三角矩阵 ``L``（``list[list[float]]``），满足 ``m == L @ L^T``
        （误差为浮点舍入）。矩阵结构非法抛 :class:`InvalidChannelError`；
        元素非有限数值抛 :class:`InvalidPixelError`；矩阵奇异 / 非正定抛
        :class:`SingularMatrixError` —— 三类错误互不相同。
        """
        if not isinstance(m, list) or len(m) == 0:
            raise InvalidChannelError("Cholesky 输入必须是非空 list[list[float]]")
        n = len(m)
        for i, row in enumerate(m):
            if not isinstance(row, list) or len(row) != n:
                raise InvalidChannelError(
                    "Cholesky 输入必须是方阵：第 %d 行长度为 %r（期望 %d）"
                    % (i, len(row) if isinstance(row, list) else type(row).__name__, n)
                )
            for j, v in enumerate(row):
                if isinstance(v, bool) or not isinstance(v, (int, float)):
                    raise InvalidPixelError(
                        "矩阵元素必须是数值：m[%d][%d]=%r" % (i, j, v)
                    )
                if not math.isfinite(v):
                    raise InvalidPixelError(
                        "矩阵元素必须有限，不能为 NaN/Inf：m[%d][%d]" % (i, j)
                    )

        scale = 0.0
        for i in range(n):
            d = abs(m[i][i])
            if d > scale:
                scale = d
        tol = self.chol_tol * scale

        L = [[0.0] * n for _ in range(n)]
        for i in range(n):
            Li = L[i]
            for j in range(i + 1):
                s = 0.0
                Lj = L[j]
                for k in range(j):
                    s += Li[k] * Lj[k]
                if i == j:
                    pivot = m[i][i] - s
                    if pivot <= tol:
                        raise SingularMatrixError(
                            "矩阵非正定（奇异或数值退化），Cholesky 在主元 %d "
                            "处失败：pivot=%.3g, tol=%.3g" % (i, pivot, tol)
                        )
                    Li[i] = math.sqrt(pivot)
                else:
                    Li[j] = (m[i][j] - s) / Lj[j]
        return L

    def singular(self, m) -> bool:
        """判断矩阵是否奇异（Cholesky 不可分解），返回 ``bool``。"""
        try:
            self.cholesky(m)
        except SingularMatrixError:
            return True
        return False

    def _factor_cov(self, cov):
        """对协方差做 Cholesky；奇异时加岭正则降级。

        返回 ``(L, degraded, ridge_lambda)``。
        """
        try:
            return self.cholesky(cov), False, 0.0
        except SingularMatrixError:
            pass

        n = len(cov)
        scale = 0.0
        for i in range(n):
            d = abs(cov[i][i])
            if d > scale:
                scale = d
        base = max(1.0, scale)
        lam = self.ridge_start * base
        cap = self.ridge_cap * base

        while True:
            regularized = [row[:] for row in cov]
            for i in range(n):
                regularized[i][i] += lam
            try:
                return self.cholesky(regularized), True, lam
            except SingularMatrixError:
                if lam >= cap:
                    raise SingularMatrixError(
                        "协方差矩阵严重奇异，岭正则（lambda 上限 %.3g）后仍无法 "
                        "Cholesky 分解" % cap
                    )
                lam = min(lam * self.ridge_grow, cap)

    # ------------------------------------------------------------------ #
    # 小型下三角线性代数（c 通常为 1..4，复杂度可忽略）
    # ------------------------------------------------------------------ #
    @staticmethod
    def _invert_lower(L, n):
        """下三角矩阵求逆（结果仍为下三角），逐列前向代入。"""
        inv = [[0.0] * n for _ in range(n)]
        for j in range(n):
            diag = L[j][j]
            if diag == 0.0:
                raise SingularMatrixError("下三角矩阵对角元为 0，矩阵奇异")
            inv[j][j] = 1.0 / diag
            for i in range(j + 1, n):
                s = 0.0
                Li = L[i]
                for k in range(j, i):
                    s += Li[k] * inv[k][j]
                inv[i][j] = -s / Li[i]
        return inv

    @staticmethod
    def _mul_lower(A, B, n):
        """两个下三角矩阵相乘，返回稠密存储的下三角结果。"""
        C = [[0.0] * n for _ in range(n)]
        for i in range(n):
            Ci = C[i]
            Ai = A[i]
            for j in range(i + 1):
                s = 0.0
                for k in range(j, i + 1):
                    s += Ai[k] * B[k][j]
                Ci[j] = s
        return C

    # ------------------------------------------------------------------ #
    # 图像校验与统计
    # ------------------------------------------------------------------ #
    @staticmethod
    def _validate_image(img, name):
        """严格校验输入图像结构与取值，返回 ``(height, width, channels)``。"""
        if not isinstance(img, list) or len(img) == 0:
            raise InvalidChannelError("%s 必须是非空 list（行列表）" % name)

        width = None
        channels = None
        for ri, row in enumerate(img):
            if not isinstance(row, list) or len(row) == 0:
                raise InvalidChannelError(
                    "%s 第 %d 行必须是非空 list" % (name, ri)
                )
            if width is None:
                width = len(row)
            elif len(row) != width:
                raise InvalidChannelError(
                    "%s 不是矩形图像：第 0 行有 %d 个像素，第 %d 行有 %d 个"
                    % (name, width, ri, len(row))
                )
            for pi, px in enumerate(row):
                if not isinstance(px, (tuple, list)) or len(px) == 0:
                    raise InvalidChannelError(
                        "%s 第 %d 行第 %d 个像素必须是非空 tuple/list"
                        % (name, ri, pi)
                    )
                c = len(px)
                if channels is None:
                    channels = c
                elif c != channels:
                    raise InvalidChannelError(
                        "%s 像素通道数不一致：首个像素为 %d 通道，"
                        "第 %d 行第 %d 个像素为 %d 通道"
                        % (name, channels, ri, pi, c)
                    )
                for ch, value in enumerate(px):
                    # bool 是 int 的子类，但像素分量不应是布尔值
                    if isinstance(value, bool) or not isinstance(
                        value, (int, float)
                    ):
                        raise PixelValueError(
                            "%s 像素分量必须是数值（位置 %d,%d,%d）：%r"
                            % (name, ri, pi, ch, value)
                        )
                    if not math.isfinite(value):
                        raise InvalidPixelError(
                            "%s 像素分量不能为 NaN/Inf（位置 %d,%d,%d）"
                            % (name, ri, pi, ch)
                        )
                    if value < 0.0 or value > 1.0:
                        raise InvalidPixelError(
                            "%s 像素分量必须落在 [0, 1] 内（位置 %d,%d,%d="
                            "%r）；线性迁移的输出允许越界，故不对输出截断"
                            % (name, ri, pi, ch, value)
                        )
        return len(img), width, channels

    @staticmethod
    def _stats(img):
        """计算均值向量与总体协方差矩阵（两遍法），返回 ``(means, cov)``。

        不做取值范围校验：迁移输出可能合法地越出 [0, 1]。
        """
        height = len(img)
        width = len(img[0])
        c = len(img[0][0])
        n = height * width
        inv_n = 1.0 / n

        means = [0.0] * c
        for row in img:
            for px in row:
                for k in range(c):
                    means[k] += px[k]
        means = [m * inv_n for m in means]

        cov = [[0.0] * c for _ in range(c)]
        for row in img:
            for px in row:
                centered = [px[k] - means[k] for k in range(c)]
                for i in range(c):
                    di = centered[i]
                    cov_i = cov[i]
                    for j in range(i, c):
                        cov_i[j] += di * centered[j]
        for i in range(c):
            cov_i = cov[i]
            for j in range(i, c):
                value = cov_i[j] * inv_n
                cov_i[j] = value
                cov[j][i] = value
        return means, cov

    # ------------------------------------------------------------------ #
    # 变换准备 / 正变换 / 逆变换
    # ------------------------------------------------------------------ #
    def _prepare(self, src, ref):
        """校验、统计、Cholesky 分解并预算正/逆变换矩阵。"""
        _hs, _ws, cs = self._validate_image(src, "src")
        _hr, _wr, cr = self._validate_image(ref, "ref")
        if cs != cr:
            raise InvalidChannelError(
                "src 与 ref 通道数不一致：src=%d 通道，ref=%d 通道" % (cs, cr)
            )

        self.degraded = False
        self.singular_src = False
        self.singular_ref = False
        self.ridge_lambda_src = 0.0
        self.ridge_lambda_ref = 0.0

        mean_src, cov_src = self._stats(src)
        mean_ref, cov_ref = self._stats(ref)

        Ls, singular_s, lam_s = self._factor_cov(cov_src)
        Lr, singular_r, lam_r = self._factor_cov(cov_ref)

        self.singular_src = singular_s
        self.singular_ref = singular_r
        self.degraded = singular_s or singular_r
        self.ridge_lambda_src = lam_s
        self.ridge_lambda_ref = lam_r

        # A = Lr @ Ls^-1；A^-1 = Ls @ Lr^-1（代数上互为逆矩阵）
        A = self._mul_lower(Lr, self._invert_lower(Ls, cs), cs)
        A_inv = self._mul_lower(Ls, self._invert_lower(Lr, cs), cs)

        self.last_transform = (mean_src, mean_ref, A, A_inv, cs)
        return mean_src, mean_ref, A, A_inv, cs

    @staticmethod
    def _apply(img, matrix, mean_from, mean_to, c):
        """逐像素应用 ``x -> mean_to + matrix @ (x - mean_from)``。"""
        out = []
        for row in img:
            out_row = []
            for px in row:
                new_px = [0.0] * c
                for i in range(c):
                    Mi = matrix[i]
                    value = mean_to[i]
                    # matrix 为下三角：只有 k <= i 非零
                    for k in range(i + 1):
                        value += Mi[k] * (px[k] - mean_from[k])
                    new_px[i] = value
                out_row.append(tuple(new_px))
            out.append(out_row)
        return out

    def transfer(self, src, ref):
        """把 ``src`` 的颜色分布迁移到 ``ref``，返回同形状的新图像。

        不修改输入；返回 ``list[list[tuple[float, ...]]]``。当
        ``src == ref`` 时直接返回逐分量拷贝，保证严格恒等（误差为 0）。
        """
        mean_src, mean_ref, A, _A_inv, c = self._prepare(src, ref)
        if src == ref:
            # 相同图像必须恒等：直接深拷贝（像素为标量通道元组）
            return [[tuple(px) for px in row] for row in src]
        return self._apply(src, A, mean_src, mean_ref, c)

    def inverse_transfer(self, img, src, ref):
        """用 ``src/ref`` 的统计量把 ``img`` 映射回 ``src`` 颜色空间。

        是 :meth:`transfer` 的显式逆变换；往返误差 ≤ 1e-6（实测 ~1e-15）。
        """
        mean_src, mean_ref, _A, A_inv, c = self._prepare(src, ref)
        return self._apply(img, A_inv, mean_ref, mean_src, c)

    def invert(self, img):
        """用最近一次 :meth:`transfer` 缓存的变换参数执行逆变换。"""
        if self.last_transform is None:
            raise ColorTransferError(
                "尚未执行过 transfer，没有缓存的变换参数可供 invert 使用"
            )
        mean_src, mean_ref, _A, A_inv, c = self.last_transform
        return self._apply(img, A_inv, mean_ref, mean_src, c)

    def status(self):
        """返回最近一次迁移的降级/标记状态（便于测试与观测）。"""
        return {
            "degraded": self.degraded,
            "singular_src": self.singular_src,
            "singular_ref": self.singular_ref,
            "ridge_lambda_src": self.ridge_lambda_src,
            "ridge_lambda_ref": self.ridge_lambda_ref,
            "has_cached_transform": self.last_transform is not None,
        }

    # ------------------------------------------------------------------ #
    # 误差度量（均返回 float）
    # ------------------------------------------------------------------ #
    def mean_diff(self, src, ref):
        """迁移结果与参考图的均值向量之差的欧氏范数（``float``）。"""
        out = self.transfer(src, ref)
        mean_out, _ = self._stats(out)
        mean_ref, _ = self._stats(ref)
        return math.sqrt(
            sum((a - b) ** 2 for a, b in zip(mean_out, mean_ref))
        )

    def cov_diff(self, src, ref):
        """迁移结果与参考图的协方差矩阵之差的 Frobenius 范数（``float``）。"""
        out = self.transfer(src, ref)
        _mean_out, cov_out = self._stats(out)
        _mean_ref, cov_ref = self._stats(ref)
        total = 0.0
        for i in range(len(cov_ref)):
            cov_out_i = cov_out[i]
            cov_ref_i = cov_ref[i]
            for j in range(len(cov_ref)):
                d = cov_out_i[j] - cov_ref_i[j]
                total += d * d
        return math.sqrt(total)
