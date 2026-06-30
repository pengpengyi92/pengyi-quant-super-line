# CHANGELOG — PENGYI QUANT SUPER LINE

---

## 2026-06-06 · 项目初始化 + 地基搭建

### 新建
- 创建项目文件夹 `wq_alpha_reproduction/`，确立完整目录结构
- `data/fetcher.py`：TushareFetcher（A 股）+ YFinanceFetcher（美股 S&P 500）
- `data/preprocessor.py`：ASharePreprocessor + USEquityPreprocessor，输出标准 `(dates × stocks)` parquet 矩阵
- `engine/operators.py`：25 个 WQ Brain 算子实现
- `engine/executor.py`：eval + namespace 执行引擎，支持单个 / 批量运行
- `evaluation/ic.py`：IC / Rank IC / ICIR / IC decay / 换手率
- `evaluation/returns.py`：分桶收益 / 多空净值 / 回测统计指标
- `evaluation/report.py`：批量因子报告 + 因子相关性矩阵
- `tests/test_operators.py`：37 个单元测试

### 修复
- `operators.py` 中 `max/min/abs/log` 覆盖 Python 内置函数导致 rolling 调用失败 → 用 `_builtin_max` 保留内置引用
- `decay_linear` 的 `_wma` 函数假设 arr 长度固定为 d，实际 pandas 传入可变长度 → 改为动态裁剪 weights

### 测试结果
- `pytest tests/test_operators.py`：**37 passed, 0 failed**

### 待做
- `factors/alpha_list.py`：等 Pengyi 整理 140+ WQ Brain 因子表达式
- Tushare token 配置 + 真实数据拉取
- notebooks 系列
