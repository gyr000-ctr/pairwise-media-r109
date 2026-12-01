"""imgseamcarve 核心 API（初始未实现，仅标准库）。"""


class SeamCarve:
    def __init__(self, image):
        """构造"""
        raise NotImplementedError

    def seam(self):
        """最小接缝"""
        raise NotImplementedError

    def carve(self, n):
        """裁剪 n 次"""
        raise NotImplementedError
