"""多频带融合：拉普拉斯金字塔 + 逐带取大（仅使用 Python 标准库）。

实现对任意宽高的图像工作：

* 高斯金字塔逐级 2×2 盒式平均下采样（奇数边长时复制边缘补齐）；
* 拉普拉斯带 = 本层高斯层 − 上采样后的下一层高斯层；最顶层保留高斯层本身；
* 融合时对每一带做逐元素取大，然后按金字塔层级自顶向下重构；
* 下采样与上采样都严格按层级尺寸进行，因此重构与逐带重构之和严格线性一致。
"""

import math

__all__ = [
    "BandFuse",
    "reconstruct",
    "pyramid",
    "fuse",
    "BandFuseError",
    "LevelsError",
    "ImageSizeError",
]


class BandFuseError(ValueError):
    """imgbandfuse 的通用错误基类。"""


class LevelsError(BandFuseError):
    """层数非法（非正整数，或超过图像尺寸允许的上限）。"""


class ImageSizeError(BandFuseError):
    """图像尺寸 / 像素值非法。"""


# ---------------------------------------------------------------------------
# 基础校验
# ---------------------------------------------------------------------------

def _size(image):
    """校验并返回 (h, w)，不合法时报图像尺寸错误。"""
    if not isinstance(image, (list, tuple)):
        raise ImageSizeError("invalid image size: image must be a sequence of rows")
    h = len(image)
    if h == 0:
        raise ImageSizeError("invalid image size: empty image")
    first = image[0]
    if not isinstance(first, (list, tuple)):
        raise ImageSizeError("invalid image size: rows must be sequences")
    w = len(first)
    if w == 0:
        raise ImageSizeError("invalid image size: empty row")
    for row in image:
        if not isinstance(row, (list, tuple)) or len(row) != w:
            raise ImageSizeError("invalid image size: ragged rows")
    return h, w


def _to_floats(image):
    """返回图像的浮点副本；非数值或非有限值报值错误。"""
    h, w = _size(image)
    out = []
    append = out.append
    for row in image:
        converted = []
        cappend = converted.append
        for v in row:
            if isinstance(v, bool):
                f = float(v)
            elif isinstance(v, (int, float)):
                f = float(v)
            else:
                raise ImageSizeError("invalid image values: non-numeric value")
            if not math.isfinite(f):
                raise ImageSizeError("invalid image values: non-finite value")
            cappend(f)
        append(converted)
    return out


def _levels_for_size(h, w):
    """层数 = floor(log2(min(w, h))) + 1（对正整数精确）。"""
    n = h if h < w else w
    return n.bit_length()  # == floor(log2(n)) + 1 for n >= 1


# ---------------------------------------------------------------------------
# 金字塔 / 重构的底层算子
# ---------------------------------------------------------------------------

def _down(img):
    """2×2 盒式下采样；奇数边界复制边缘。"""
    h = len(img)
    w = len(img[0])
    sh = (h + 1) >> 1
    sw = (w + 1) >> 1
    out = []
    append = out.append
    if (h & 1) == 0 and (w & 1) == 0:
        for y in range(0, h, 2):
            r0 = img[y]
            r1 = img[y + 1]
            append([(r0[i] + r0[i + 1] + r1[i] + r1[i + 1]) * 0.25
                    for i in range(0, w, 2)])
    else:
        for y in range(sh):
            y0 = y << 1
            r0 = img[y0]
            r1 = img[y0 + 1] if y0 + 1 < h else r0
            row = []
            rappend = row.append
            for x in range(sw):
                x0 = x << 1
                x1 = x0 + 1 if x0 + 1 < w else x0
                rappend((r0[x0] + r0[x1] + r1[x0] + r1[x1]) * 0.25)
            append(row)
    return out


def _sub_up(img, small):
    """img − 最近邻上采样(small)，两者尺寸已满足 ceil 关系。"""
    h = len(img)
    w = len(img[0])
    out = []
    append = out.append
    for y in range(h):
        row = img[y]
        srow = small[y >> 1]
        append([row[x] - srow[x >> 1] for x in range(w)])
    return out


def _add_up(band, small):
    """band + 最近邻上采样(small)。"""
    h = len(band)
    w = len(band[0])
    out = []
    append = out.append
    for y in range(h):
        row = band[y]
        srow = small[y >> 1]
        append([row[x] + srow[x >> 1] for x in range(w)])
    return out


def _max_band(a, b):
    return [[x if x >= y else y for x, y in zip(ra, rb)] for ra, rb in zip(a, b)]


# ---------------------------------------------------------------------------
# 公开 API
# ---------------------------------------------------------------------------

def _validate_bands(bands):
    """把带列表转换为浮点列表并校验相邻层尺寸符合 ceil 关系。"""
    if not isinstance(bands, (list, tuple)) or len(bands) == 0:
        raise ImageSizeError("invalid bands: must be a non-empty sequence")
    result = []
    prev = None
    for band in bands:
        floats = _to_floats(band)
        h = len(floats)
        w = len(floats[0])
        if prev is not None and (h, w) != ((prev[0] + 1) >> 1, (prev[1] + 1) >> 1):
            raise ImageSizeError("invalid bands: inconsistent pyramid dimensions")
        result.append(floats)
        prev = (h, w)
    return result


def _collapse(bands):
    """自顶向下重构；bands 已按从大到小排列。"""
    cur = bands[-1]
    for k in range(len(bands) - 2, -1, -1):
        cur = _add_up(bands[k], cur)
    return cur


def reconstruct(bands):
    """由（从大到小的）拉普拉斯带重构图像。"""
    return _collapse(_validate_bands(bands))


def pyramid(image, levels):
    """构建拉普拉斯金字塔（模块级便捷函数）。"""
    return BandFuse(levels).pyramid(image)


def fuse(a, b, levels):
    """融合两幅同尺寸图像（模块级便捷函数）。"""
    return BandFuse(levels).fuse(a, b)


class BandFuse:
    def __init__(self, levels):
        """构造；levels 为正整数（不得超过图像允许的层数上限）。"""
        if isinstance(levels, bool) or not isinstance(levels, int):
            raise LevelsError("invalid levels: must be a positive integer")
        if levels < 1:
            raise LevelsError("invalid levels: must be a positive integer")
        self.levels = levels

    # -- 尺寸信息 -----------------------------------------------------

    def levels_for(self, image):
        """该图像按公式允许的层数 floor(log2(min(w,h)))+1。"""
        h, w = _size(image)
        return _levels_for_size(h, w)

    def bands(self, image):
        """该图像实际使用的带数（不超过图像上限）。"""
        h, w = _size(image)
        return min(self.levels, _levels_for_size(h, w))

    # -- 处理 ---------------------------------------------------------

    def _limit(self, h, w):
        limit = _levels_for_size(h, w)
        if self.levels > limit:
            raise LevelsError(
                "invalid levels: %d exceeds the maximum %d allowed by "
                "image size %dx%d" % (self.levels, limit, w, h))
        return limit

    def pyramid(self, image):
        """返回拉普拉斯金字塔带（列表，从全尺寸到最顶层）。"""
        h, w = _size(image)
        self._limit(h, w)
        current = _to_floats(image)
        result = []
        for _ in range(self.levels - 1):
            small = _down(current)
            result.append(_sub_up(current, small))
            current = small
        result.append(current)
        return result

    def fuse_bands(self, a, b):
        """分别构建两幅图像的金字塔，并在每一带上逐元素取大。"""
        pa = self.pyramid(a)
        pb = self.pyramid(b)
        ha = len(pa[0])
        wa = len(pa[0][0])
        hb = len(pb[0])
        wb = len(pb[0][0])
        if ha != hb or wa != wb:
            raise ImageSizeError(
                "invalid pair: image sizes differ (%dx%d vs %dx%d)"
                % (wa, ha, wb, hb))
        return [_max_band(ba, bb) for ba, bb in zip(pa, pb)]

    def fuse(self, a, b):
        """多频带融合：逐带取大后重构。"""
        ha, wa = _size(a)
        hb, wb = _size(b)
        if ha != hb or wa != wb:
            raise ImageSizeError(
                "invalid pair: image sizes differ (%dx%d vs %dx%d)"
                % (wa, ha, wb, hb))
        return _collapse(self.fuse_bands(a, b))

    def reconstruct(self, bands):
        """由带列表重构图像。"""
        return _collapse(_validate_bands(bands))
