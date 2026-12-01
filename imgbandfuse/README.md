# imgbandfuse

## 题面（可直接粘贴）

多频带融合（拉普拉斯金字塔 + 逐带取大）。约束：必须构建拉普拉斯金字塔并对每带单独融合，融合后重构与逐带重构之和一致（≤1e-9）；层数 = floor(log2(min(w,h)))+1（≤1e-12）；全等输入融合后与输入一致（≤1e-9）；取大规则在每带上与逐像素比较一致（≤1e-12）；10 万像素不超过 900 ms；非法层数上限与非法图像尺寸可区分报错。 工作目录为仓库内的 imgbandfuse/。 验收：cd imgbandfuse && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgbandfuse && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
