# Pengyi Quant Super Line

Pengyi Quant Super Line is a public-facing quant engineering production line.

The current core project is `wq_alpha_reproduction`: a Python framework for reproducing WorldQuant-style alpha expressions as testable factor research workflows.

## Positioning

This repository demonstrates:

- factor operator implementation;
- expression execution through a controlled namespace;
- cross-sectional and time-series alpha primitives;
- IC, ICIR, turnover, bucket return, and long-short evaluation helpers;
- public-safe quant engineering project packaging.

It does not include private alpha expression lists, proprietary trading signals, private datasets, API credentials, or live trading logic.

## Project Layout

```text
wq_alpha_reproduction/
  data/          data fetch and preprocessing helpers
  engine/        WorldQuant-style operators and expression executor
  evaluation/    IC, return, and report utilities
  factors/       public placeholder for alpha expression lists
  tests/         operator unit tests
```

## Usage

Install dependencies in your own Python environment:

```powershell
cd wq_alpha_reproduction
pip install -r requirements.txt
```

Run tests:

```powershell
py -m pytest tests -v
```

For real A-share data, set your own Tushare token locally:

```powershell
$env:TUSHARE_TOKEN="<your_tushare_token>"
```

## Public Boundary

The public repo keeps the engine, evaluation framework, and project structure visible. Private alpha lists, private research logs, and non-public strategy results should stay outside this repository.

## Copyright

© 2026 Pengyi Peng. All rights reserved.

Original concept, architecture, writing, and implementation by Pengyi Peng.

Unauthorized copying, scraping, redistribution, or derivative use without attribution is prohibited.
