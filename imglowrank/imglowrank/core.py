"""imglowrank 核心 API（初始未实现，仅标准库）。"""


class LowRank:
    def __init__(self, k, iters):
        """构造"""
        raise NotImplementedError

    def reconstruct(self, matrix):
        """重构"""
        raise NotImplementedError

    def singular_values(self, matrix):
        """奇异值"""
        raise NotImplementedError
