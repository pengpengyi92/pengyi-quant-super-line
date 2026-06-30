# PENGYI QUANT SUPER LINE — 项目驾驶舱

> 这个文件是给 Claude Code 看的项目上下文。每次从这个文件夹打开新对话，先读这里。

---

## 项目定位

**这是 Pengyi 的主打量化研究项目，用于面试展示。**

把在 WorldQuant Brain 平台研究的 140+ 个 alpha 因子表达式，完整复现为一套 Python 因子评估系统，最终筛选出 A 股有效因子并合成 alpha 组合。

**面试表达**：
> "我把 WorldQuant Brain 上的 140+ 个 alpha 因子表达式，复现为一套完整的 Python 因子研究系统。核心是搭建了一个 WQ 算子执行引擎（eval + 自定义 namespace 直接执行原始表达式字符串），再对接 Tushare A 股数据，对所有因子做 IC / ICIR 评估、分桶收益分析和相关性去重，筛选出在 A 股历史样本中表现稳健的因子子集，并合成 alpha 组合。"

---

## 项目背景

- **数据源**：Tushare（A 股日频数据）+ yfinance（美股日频数据）
- **因子来源**：WorldQuant Brain 平台上的原始表达式字符串（140+ 个，混合 A 股/美股逻辑）
- **目标市场**：以 A 股为主（沪深 300 / 中证 500 股票池）
- **表达式状态**：待整理（Pengyi 会以图片 + 表达式字符串的形式提供）

---

## 目录结构

```
PENGYI QUANT SUPER LINE/
├── CLAUDE.md                          ← 你现在在读的文件
├── WQ_Alpha_Reproduction_Project_Plan.md  ← 项目规划文档
└── wq_alpha_reproduction/             ← 主项目代码
    ├── requirements.txt
    ├── data/
    │   ├── fetcher.py                 ← TushareFetcher + YFinanceFetcher
    │   └── preprocessor.py           ← 标准化矩阵 (dates × stocks)
    ├── engine/
    │   ├── operators.py              ← 25 个 WQ 算子实现（已测试）
    │   └── executor.py              ← eval + namespace 执行引擎
    ├── evaluation/
    │   ├── ic.py                    ← IC / Rank IC / ICIR / 换手率
    │   ├── returns.py               ← 分桶收益 / 多空净值 / Sharpe
    │   └── report.py                ← 批量因子报告 + 因子相关性矩阵
    ├── factors/
    │   └── alpha_list.py            ← 【待建】140+ 因子表达式列表
    ├── notebooks/                   ← 【待建】演示 notebook
    └── tests/
        └── test_operators.py        ← 37 个单元测试，全部通过 ✅
```

---

## 当前进度（截至 2026-06-06）

### 已完成 ✅
- `data/fetcher.py`：TushareFetcher（A 股 OHLCV + daily_basic + adj_factor + 行业）、YFinanceFetcher（S&P 500）
- `data/preprocessor.py`：ASharePreprocessor + USEquityPreprocessor，输出标准 `(dates × stocks)` parquet 矩阵
- `engine/operators.py`：25 个 WQ 算子（rank, ts_sum, ts_mean, ts_std, ts_max, ts_min, ts_rank, delta, delay, decay_linear, correlation, covariance, log, abs, sign, signedpower, clip, min, max, scale, indneutralize, ts_skewness, ts_kurtosis, ts_zscore, if_else）
- `engine/executor.py`：AlphaExecutor，支持单个 / 批量 eval 执行
- `evaluation/ic.py`：compute_ic_series, compute_ic_summary, compute_ic_decay, compute_turnover
- `evaluation/returns.py`：compute_bucket_returns, compute_long_short_returns, compute_nav, compute_return_stats, compute_factor_return_summary
- `evaluation/report.py`：run_single_factor, run_batch_report, compute_factor_correlation, print_top_factors
- `tests/test_operators.py`：37 个单元测试，全部通过

### 待做 ⬜
- `factors/alpha_list.py`：等 Pengyi 整理 140+ 因子表达式后填入
- `notebooks/01_engine_test.ipynb`：跑通 5 个典型因子的 demo
- `notebooks/02_factor_screening.ipynb`：全量因子筛选
- `notebooks/03_portfolio_construction.ipynb`：组合构建
- 真实数据拉取：需要 Tushare token（存在环境变量 `TUSHARE_TOKEN`）

---

## 核心技术方案

### 执行引擎（最重要）

```python
# WQ 表达式字符串直接 eval，不需要写 parser
from engine.executor import AlphaExecutor
from data.preprocessor import load_matrices

matrices = load_matrices("matrix_data/ashares_hs300_20200101_20241231")
executor = AlphaExecutor(matrices)

# 原始 WQ Brain 表达式字符串，直接跑
alpha = executor.run("rank(ts_sum(adv20, 5) / close) * rank(-1 * delta(close, 7))")
# 返回 DataFrame (dates × stocks)
```

### 数据拉取

```python
from data.fetcher import TushareFetcher
fetcher = TushareFetcher(token="your_token")  # 或设 TUSHARE_TOKEN 环境变量
save_dir = fetcher.fetch_and_save(start="20200101", end="20241231", universe="hs300")

from data.preprocessor import ASharePreprocessor
matrices = ASharePreprocessor(save_dir).build()
```

### 批量因子评估

```python
from engine.executor import AlphaExecutor
from evaluation.report import run_batch_report
from factors.alpha_list import ALPHA_EXPRESSIONS  # 待建

executor = AlphaExecutor(matrices)
alphas = executor.run_batch(ALPHA_EXPRESSIONS)

summary = run_batch_report(alphas, matrices["returns"], forward_period=1, save_dir="results/")
```

---

## 关键设计决策（读懂这些，不要随便改）

1. **`eval + namespace` 方案**：所有 WQ 表达式字符串直接 `eval`，namespace 里注入算子函数和数据矩阵。优点是 140+ 个因子表达式原样复用，不需要写 parser。安全性：executor 的 `__builtins__: {}` 禁用了危险内置。

2. **`max/min/abs/log` 命名冲突**：operators.py 里的 WQ 算子 `max/min/abs/log` 会覆盖 Python 内置同名函数。已在文件顶部用 `_builtin_max = builtins.max` 保留引用，内部 rolling 调用都用 `_builtin_max`。**不要**删这几行。

3. **矩阵格式**：所有数据字段统一为 `pd.DataFrame(index=dates, columns=stocks)`，float32 存储。operator 函数全部假设输入是这个格式。

4. **A 股复权**：`preprocessor.py` 用后复权（hfq），normalize 到最新 adj_factor=1，使得最新价格等于当前市价。

5. **forward returns**：evaluation 里的 forward return 是 `returns.shift(-forward_period)`，用 log return 而不是 pct_change，和 returns 矩阵保持一致。

---

## Python 环境

- Conda 环境：`E:\anaconda\envs\pengyi`
- Python 版本：3.10.16
- 运行测试：`E:\anaconda\envs\pengyi\python.exe -m pytest tests/ -v`
- 主要依赖：pandas 2.2.3, numpy 2.0.1（见 requirements.txt）

---

## 关联项目（同为 Pengyi 量化研究体系）

| 项目 | 位置 | 定位 |
|---|---|---|
| **本项目（WQ Alpha Reproduction）** | 本文件夹 | 主打项目，真实研究成果 |
| Crypto HFT Market Making | `E:\阿波\阿波特训营3\必修3` | 方法论 demo，了解性质 |
| 期货项目 | `E:\阿波` 下某处 | 了解性质 |

---

## 下一步（按优先级）

1. Pengyi 整理 140+ WQ Brain 因子表达式 → 填入 `factors/alpha_list.py`
2. 配置 Tushare token，拉取沪深 300 过去 5 年日频数据
3. 跑 `notebooks/01_engine_test.ipynb` 验证 5 个典型因子
4. 批量跑全量因子，生成第一版因子评估报告
5. 筛选 Top 20，做分桶收益 + 组合构建
