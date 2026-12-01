# imgseamcarve

## 题面（可直接粘贴）

接缝裁剪（能量图 + 动态规划 + 增量更新）。约束：必须用动态规划求最小能量接缝，接缝能量与暴力枚举（宽 ≤10 时）最优一致（≤1e-12）；接缝必须八连通且每列恰好一条（逐列可测）；删除接缝后必须增量更新能量图，更新后与全量重算逐像素一致（≤1e-6）；重复裁剪 N 次后尺寸与解析式一致（≤1e-12）；10 万像素 × 10 次裁剪不超过 900 ms；非法目标宽度（大于原宽）可区分报错。 工作目录为仓库内的 imgseamcarve/。 验收：cd imgseamcarve && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgseamcarve && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
