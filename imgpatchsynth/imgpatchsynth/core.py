"""imgpatchsynth 核心 API（初始未实现，仅标准库）。"""


class PatchSynth:
    def __init__(self, block, overlap, seed):
        """构造"""
        raise NotImplementedError

    def candidates(self, value):
        """候选桶"""
        raise NotImplementedError

    def synthesize(self, patch, w, h):
        """合成"""
        raise NotImplementedError
