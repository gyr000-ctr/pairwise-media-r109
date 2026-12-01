# imglowrank

## 题面（可直接粘贴）

低秩去噪（SVD 截断 + 幂迭代）。约束：必须用幂迭代求前 k 个奇异值，与暴力 SVD 重构误差 ≤1e-6；幂迭代必须单调收敛（残差单调下降，可测）；k 增大时重构误差单调不增；k 等于秩时重构与精确重构一致（≤1e-6）；秩 1 矩阵必须被完整还原（≤1e-9）；10 万像素 × k=8 不超过 900 ms；非法 k（大于秩上限）可区分报错。 工作目录为仓库内的 imglowrank/。 验收：cd imglowrank && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imglowrank && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
