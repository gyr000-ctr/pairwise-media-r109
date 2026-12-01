"""imgcolortransfer 核心 API（初始未实现，仅标准库）。"""


class ColorTransfer:
    def __init__(self,):
        """构造"""
        raise NotImplementedError

    def transfer(self, src, ref):
        """迁移"""
        raise NotImplementedError

    def cholesky(self, m):
        """Cholesky 分解"""
        raise NotImplementedError
