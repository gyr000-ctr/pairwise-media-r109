# imgcolortransfer

## 题面（可直接粘贴）

颜色迁移（均值-协方差匹配 + Cholesky）。约束：必须用 Cholesky 分解协方差矩阵求变换，变换后目标图的均值与协方差分别与参考图一致（均值 ≤1e-9，协方差 ≤1e-6）；参考图与目标图相同时必须恒等（≤1e-9）；协方差奇异时必须降级并可标记（可测）；变换可逆且往返 ≤1e-6；10 万像素不超过 900 ms；非法通道数与非法奇异矩阵可区分报错。 工作目录为仓库内的 imgcolortransfer/。 验收：cd imgcolortransfer && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgcolortransfer && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
