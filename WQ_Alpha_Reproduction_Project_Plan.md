# PENGYI QUANT SUPER LINE
# WorldQuant Alpha Factor Reproduction Project

> 定位：把 WorldQuant Brain 上的 140+ 个 alpha 因子表达式，完整复现为 Python 因子研究系统。
> 目标市场：A 股（Tushare/AkShare 数据）为主，兼容部分美股逻辑因子。
> 项目性质：**可展示的量化因子研究 project**，面试主打项目，体现真实 alpha 研究能力。

---

## 项目核心价值

- 不是"跑了个 notebook"，而是搭建了一套可复用的因子研究 pipeline
- 把 WQ Brain 的表达式语言翻译成 Python 执行引擎
- 对 140+ 个因子做系统性评估，输出 IC、rank IC、分桶收益、换手率
- 筛选出 A 股有效因子，并尝试合成 alpha 组合

---

## 技术架构

```
wq_alpha_reproduction/
├── data/
│   ├── fetcher.py         # Tushare 数据拉取（日频 OHLCV + 基本面）
│   └── preprocessor.py    # 生成标准化矩阵（dates × stocks）
├── engine/
│   ├── operators.py       # 20 个核心 WQ 算子实现
│   └── executor.py        # eval + namespace 执行引擎
├── factors/
│   └── alpha_list.py      # 140+ WQ Brain 表达式列表
├── evaluation/
│   ├── ic.py              # IC / rank IC 计算
│   ├── returns.py         # 分桶收益分析
│   └── report.py          # 批量生成因子报告
└── notebooks/
    ├── 01_engine_test.ipynb       # 算子验证
    ├── 02_factor_screening.ipynb  # 全量因子筛选
    └── 03_portfolio_construction.ipynb  # 组合构建
```

---

## 核心执行引擎方案

```python
# 核心思路：eval() + 自定义 namespace，直接执行 WQ 表达式字符串
# 不需要写 parser，所有 140+ 因子表达式原样复用

namespace = {
    # 算子（Python 函数）
    'rank': wq_rank,
    'ts_sum': wq_ts_sum,
    'delta': wq_delta,
    'ts_rank': wq_ts_rank,
    'correlation': wq_corr,
    'decay_linear': wq_decay_linear,
    'indneutralize': wq_indneutralize,
    # 数据字段（dates × stocks DataFrame）
    'close': close_matrix,
    'returns': ret_matrix,
    'volume': vol_matrix,
    'adv20': adv20_matrix,
    'cap': cap_matrix,
}

alpha = eval("rank(ts_sum(adv20, 5) / close) * rank(-1 * delta(close, 7))", namespace)
# alpha shape: (dates, stocks) — 直接可用于因子评估
```

---

## 需要实现的核心算子（约 20 个）

| 类别 | 算子 | 说明 |
|---|---|---|
| 截面 | `rank` | 截面百分位排名，结果 [0, 1] |
| 截面 | `indneutralize` | 行业中性化 |
| 时序 | `ts_sum` | 滚动求和 |
| 时序 | `ts_rank` | 滚动排名 |
| 时序 | `ts_mean` | 滚动均值 |
| 时序 | `ts_std` | 滚动标准差 |
| 时序 | `ts_max` / `ts_min` | 滚动极值 |
| 差分 | `delta` | 一阶差分（t 与 t-d 之差） |
| 衰减 | `decay_linear` | 线性衰减加权 |
| 相关 | `correlation` | 滚动相关系数 |
| 基础 | `log`, `abs`, `sign` | 数学基础算子 |
| 基础 | `signedpower` | 带符号幂次 |

---

## 数据字段映射：Tushare → WQ Brain

| WQ 字段 | Tushare 来源 | 处理方式 |
|---|---|---|
| `close` | `daily.close` | 后复权 |
| `open / high / low` | `daily.open/high/low` | 后复权 |
| `returns` | `close.pct_change()` | 直接计算 |
| `volume` | `daily.vol` | 原始值 |
| `vwap` | `daily_basic.vwap` | 直接取 |
| `adv20` | `volume.rolling(20).mean()` | 预计算 |
| `cap` | `daily_basic.total_mv` | 市值（万元） |
| `indneutralize` | 申万一级行业 | `stk_industry` 接口 |

---

## 因子评估指标

每个因子输出以下指标：

| 指标 | 含义 |
|---|---|
| IC | 因子值与下期收益的 Pearson 相关 |
| Rank IC (ICIR) | IC 均值 / IC 标准差，稳定性度量 |
| IC_mean | 样本期内 IC 均值 |
| IC_std | IC 波动率 |
| 正 IC 占比 | IC > 0 的比例 |
| 分桶收益 | 按因子值分 5 桶，多空收益差 |
| 换手率 | 因子值每期变化程度 |

---

## 项目里程碑

### Phase 1：地基（1 周）
- [ ] 搭建 Tushare 数据拉取，生成标准化矩阵（5 年日频，沪深 300 / 中证 500 股票池）
- [ ] 实现 20 个核心算子，每个算子写单元测试
- [ ] 搭建 executor.py，跑通 5 个典型因子，验证结果合理

### Phase 2：批量评估（1 周）
- [ ] 把 140+ 因子全部跑通
- [ ] 输出全量因子的 IC / ICIR 排名表
- [ ] 输出因子相关性矩阵（识别因子冗余）

### Phase 3：精选与组合（1 周）
- [ ] 按 IC 和 ICIR 筛选 Top 20 因子
- [ ] 做分桶收益分析和多空组合净值曲线
- [ ] 尝试等权 / IC 加权合成 alpha 组合

### Phase 4：项目包装（可选）
- [ ] 整理 README 和因子评估报告
- [ ] 准备面试讲解版本（方法论 + 结果 + 边界说明）

---

## 面试定位表达

> "我把在 WorldQuant Brain 平台上研究的 140+ 个 alpha 因子，完整复现为一套 Python 因子评估系统。
> 核心工作是搭建一个 WQ 算子执行引擎，用 eval + 自定义 namespace 直接执行原始表达式字符串，
> 再对接 Tushare A 股数据，对所有因子做 IC / ICIR 评估、分桶收益分析和相关性去重，
> 最终筛选出在 A 股历史样本中表现稳健的因子子集，并合成 alpha 组合。"

---

## 关联项目（同为 PENGYI QUANT SUPER LINE 体系）

- **Crypto HFT Market Making Demo**：高频做市方法论 demo，了解性质，不作为主打
- **期货 Project**：初步了解式 project，展示衍生品基础认知
- **本项目（WQ Alpha Reproduction）**：主打项目，体现真实因子研究能力和可落地的工程实现
