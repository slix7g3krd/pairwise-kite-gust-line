# pairwise-kite-gust-line

## 领域

游戏、图形与多媒体

## 主题

风筝的阵风合并与失速姿态

## 说明

风场按单调时钟合并、张力按物理子步求解、攻角按连续姿态积分。

初始状态下 `game/kite.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
