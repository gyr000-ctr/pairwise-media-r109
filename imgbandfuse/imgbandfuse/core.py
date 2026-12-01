"""imgbandfuse 核心 API（初始未实现，仅标准库）。"""


class BandFuse:
    def __init__(self, levels):
        """构造"""
        raise NotImplementedError

    def pyramid(self, image):
        """金字塔"""
        raise NotImplementedError

    def fuse(self, a, b):
        """融合"""
        raise NotImplementedError
