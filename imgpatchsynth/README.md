# imgpatchsynth

## 题面（可直接粘贴）

纹理合成（最小误差边界 + 候选剪枝哈希）。约束：必须用候选剪枝（按重叠均值的哈希分桶），剪枝后的最优候选与全搜索一致（≤1e-12）；合成块之间的重叠边界误差单调不增（可测）；输出尺寸与块布局一致（≤1e-12）；同种子完全可复现；候选桶为空时必须回退全搜索（可测）；1 万块不超过 900 ms；非法块尺寸与非法重叠可区分报错。 工作目录为仓库内的 imgpatchsynth/。 验收：cd imgpatchsynth && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgpatchsynth && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
