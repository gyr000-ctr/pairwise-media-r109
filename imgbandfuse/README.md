# imgbandfuse

## 题面（可直接粘贴）

多频带融合（拉普拉斯金字塔 + 逐带取大）。约束：必须构建拉普拉斯金字塔并对每带单独融合，融合后重构与逐带重构之和一致（≤1e-9）；层数 = floor(log2(min(w,h)))+1（≤1e-12）；全等输入融合后与输入一致（≤1e-9）；取大规则在每带上与逐像素比较一致（≤1e-12）；10 万像素不超过 900 ms；非法层数上限与非法图像尺寸可区分报错。 工作目录为仓库内的 imgbandfuse/。 验收：cd imgbandfuse && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgbandfuse && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 实现说明

- `BandFuse(levels)`：构造时校验层数为正整数；`levels_for(image)` 给出公式层数
  `floor(log2(min(w,h)))+1`，`bands(image)` 给出实际使用带数 `min(levels, levels_for(image))`。
- `pyramid(image)`：每层用 2×2 盒式平均下采样得到高斯层，拉普拉斯带
  `band[k] = gaussian[k] - upsample(gaussian[k+1])`（最近邻上采样、偶数对齐）；最顶层保留高斯层本身。
  奇数边长时下采样复制边缘补齐，因此任意宽高均可工作。
- `fuse(a, b)` / `fuse_bands(a, b)`：两幅金字塔每一带逐元素 `max` 后自顶向下重构。
  因为下采样/上采样都是逐层精确的线性算子，`fuse` 结果与对融合带直接重构之和严格一致（数值 ≤1e-9）。
- `reconstruct(bands)`：由带列表重构。
- 错误类型：`LevelsError`（非法层数，含超过图像尺寸允许上限）、`ImageSizeError`
  （图像尺寸或像素值非法、两图尺寸不一致、NaN/Inf）。二者均继承 `ValueError`，可分别捕获。
- 复杂度 O(pixels)（金字塔总像素约 4/3 原图），10 万像素全层融合典型 <100 ms。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
