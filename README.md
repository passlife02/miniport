# miniport · 迷你组合实验室

一个**离线优先**的股票组合体检工具：给它一份持仓 CSV 和一份价格 CSV，它用中文告诉你——赚了多少、波动多大、**风险到底来自哪只股票**、历史最大回撤有多深多久才修复、持仓集中不集中，以及如果要再平衡，每只股票该买/卖多少股。

纯 Python 命令行，输出 **Markdown 报告 / 终端表格 / JSON**，不画图、不联网也能跑。

> 本项目是开源项目 [bharinosha/portfolio-analysis](https://github.com/bharinosha/portfolio-analysis)（MIT，其本身衍生自 [fmilthaler/FinQuant](https://github.com/fmilthaler/FinQuant)）的衍生作品，经过重命名、改造与新增功能。上游归属、许可证全文和逐条修改清单见 [NOTICE](NOTICE)。

## 为什么是它

| | 说明 |
|---|---|
| 🧾 **不止是收益表** | 大多数组合工具只算收益率和波动；miniport 的核心是**边际风险贡献**、**回撤画像（峰/谷/修复日期）**、**集中度 HHI** 和**自融资再平衡清单** |
| 🔌 **离线优先** | 内置 2015–2017 四只美股（GOOG / AMZN / MCD / DIS）的 754 个交易日演示数据，克隆后无需 API key、无需联网即可运行全部命令 |
| 🇨🇳 **中文 Markdown 报告** | 一条 `miniport demo` 生成七个章节的体检报告，直接贴进笔记或仓库 |
| 🤖 **机器可读** | `--json` 输出与报告同一份数字，方便接入看板或自动化 |
| 🧩 **自带数据即可** | 任何宽表价格 CSV（第一列日期、其余列标的）都能驱动全部功能；也可选 Yahoo Finance 在线拉取 |

## 安装

需要 Python ≥ 3.10。

```bash
git clone https://github.com/passlife02/miniport.git
cd miniport

# 推荐：可编辑安装（含命令行入口 miniport）
pip install -e .

# 或者只装运行依赖，不安装包
pip install -r requirements.txt   # 等价于 pip install numpy pandas scipy scikit-learn
python -m miniport demo
```

可选组件：

```bash
pip install -e ".[live]"   # 在线行情（yfinance）
pip install -e ".[dev]"    # 测试（pytest）
```

## 30 秒上手

```bash
# 1) 用内置演示持仓和行情，直接看一份完整体检报告
miniport demo

# 2) 体检自己的持仓（没有 --csv 时用内置演示行情，需标的在行情里）
miniport checkup demo/holdings.csv -o report.md --json report.json

# 3) 用自己的价格 CSV
miniport checkup my_holdings.csv --csv my_prices.csv -o report.md

# 4) 在线拉取最近 3 年真实行情（需先安装 [live]）
miniport checkup my_holdings.csv --live --years 3
```

`miniport demo` 的输出节选（固定演示数据，所有数字可复现）：

```text
**组合总市值：$29,763.91**

| 标的 | 持仓数量 | 最新价 | 市值 | 权重 | 成本价 | 浮动盈亏 | 收益率 |
|---|---:|---:|---:|---:|---:|---:|---:|
| GOOG | 12 | $1,046.40 | $12,556.80 | 42.19% | $520.00 | +$6,316.80 | +101.23% |
| AMZN | 8 | $1,169.47 | $9,355.76 | 31.43% | $315.00 | +$6,835.76 | +271.26% |
| MCD | 30 | $172.12 | $5,163.60 | 17.35% | $92.00 | +$2,403.60 | +87.09% |
| DIS | 25 | $107.51 | $2,687.75 | 9.03% | $95.00 | +$312.75 | +13.17% |
```

完整示例见 [examples/sample_report.md](examples/sample_report.md)。

## 输入格式

### 持仓 CSV（`checkup` 的输入）

```csv
ticker,shares,cost
GOOG,12,520.00
AMZN,8,315.00
MCD,30,92.00
DIS,25,95.00
```

- `ticker`：股票代码，大小写不敏感，自动转大写；重复代码会合并（股数相加、成本按股数加权）。
- `shares`：持有股数，必须为正数。
- `cost`：可选，每股平均成本；缺失时该行不计算浮动盈亏。

### 价格 CSV（`--csv`）

```csv
Date,GOOG,AMZN,MCD,DIS
2015-01-02,524.81,308.52,85.78,90.59
2015-01-05,513.87,302.19,84.84,89.26
```

- 第一列是日期，其余每列是一只标的（收盘价或复权价，正数）。
- 中间偶发的缺失值用前值填充；某列在开头的空缺无法回填，对应日期整行剔除；重复日期保留最后一条，日期自动排序。列名与代码匹配时不区分大小写。
- 有效交易日至少 60 天；组合优化、有效前沿等命令至少需要 2 只标的。
- 价格必须为正数；收益按简单日收益率计算，年化按 252 个交易日。

## 命令一览

所有行情相关命令共享通用选项：

| 选项 | 作用 |
|---|---|
| `--csv PATH` | 指定价格宽表 CSV；省略则使用内置演示行情（仅包含 GOOG/AMZN/MCD/DIS） |
| `--live` | 用 Yahoo Finance 拉取在线行情（需 `pip install yfinance`，仅限 `--live` 时才导入） |
| `--years N` | 在线拉取的年数，默认 3 |
| `--risk-free R` | 年化无风险利率，默认 0.02 |
| `--json PATH` | 把与终端/报告相同的数字写成 JSON |

| 命令 | 它回答什么问题 |
|---|---|
| `miniport demo` | 不传任何文件，用内置持仓和演示行情生成完整报告 |
| `miniport checkup HOLDINGS.csv` | **旗舰命令**：持仓 → 中文 Markdown 体检报告（估值、绩效、风险贡献、回撤、集中度、再平衡清单、结论） |
| `miniport performance [TICKER...]` | 给定权重（`--weights GOOG:0.6,AMZN:0.4`）或默认最大夏普组合的 CAGR、波动、夏普、索提诺、最大回撤、卡玛、胜率、最好/最差单日 |
| `miniport rebalance --value 50000 --weights GOOG:0.5,AMZN:0.5 --target GOOG:0.4,AMZN:0.6` | 从当前权重到目标权重，每只标的买/卖多少股、多少钱、双边换手率（`--value` 默认 100000） |
| `miniport optimize --method max-sharpe` | 组合优化：`max-sharpe` / `min-vol` / `target-return --target 0.20` / `target-vol --target 0.25`（后两者必须给 `--target`） |
| `miniport frontier [--points 12]` | 有效前沿：只打印非支配（同风险下收益不更低）的风险-收益点，`--points` 是目标收益网格点数 |
| `miniport screen [--top 15]` | 多因子打分：动量、趋势、低波、回撤、夏普的截面百分位排名 |
| `miniport correlation` | 日收益相关矩阵 |
| `miniport xirr flows.csv` | 按日期+金额现金流计算资金加权年化收益率 XIRR（列：`date,amount`） |
| `miniport monte-carlo [--trials 20000] [--seed 7]` | 随机权重组合的年化收益/波动/夏普分布，以及最优随机组合（种子固定则结果可复现） |

查看任一命令的完整参数：`miniport <命令> --help`。

### `checkup` 的专属选项

| 选项 | 作用 |
|---|---|
| `--target {max-sharpe,equal,none}` | 再平衡目标，默认 `max-sharpe`（样本内最大夏普组合）；`equal` 等权；`none` 只看持仓不做再平衡 |
| `-o, --out FILE.md` | 把 Markdown 报告写入文件（终端只打印文件路径）；省略则打印到标准输出 |
| `--json PATH` | 输出同一份体检的机器可读 JSON |

退出码：`0` 成功；`2` 输入/数据错误，并在 stderr 给出中文原因（如缺列、价格非正、样本太短、找不到 ticker）。

### JSON 里有什么

`checkup --json` 输出的顶层字段：

```text
tool, generated_on, data_range{start,end,sessions}, risk_free, value,
holdings[{ticker,shares,price,market_value,weight,cost,pnl,pnl_pct}],
weights{ticker: weight},
metrics{days,years,total_return,cagr,volatility,sharpe,sortino,max_drawdown,
calmar,hit_rate,best_day,worst_day},
risk_contributions[{ticker,weight,marginal_vol,risk_contribution,risk_pct}],
annual_volatility,
concentration{hhi,effective_holdings,top_weight,top3_weight},
drawdown{max_drawdown,peak_date,trough_date,recovery_date,recovered,
decline_sessions,recovery_sessions,underwater_sessions,current_drawdown},
target{method,expected_return,volatility,sharpe,weights{ticker: weight}} | null,
orders[{ticker,current_weight,target_weight,delta_weight,action,shares,value,price}],
turnover, verdicts[]
```

其中 `action` 为 `buy` / `sell` / `hold`；`value` 为带符号的买卖金额；`risk_contribution` 为年化小数（各项之和等于 `annual_volatility`）；`underwater_sessions` 仅在未修复时有值。

## 体检报告怎么读

1. **资产与权重**：市值、权重、成本、浮动盈亏。
2. **收益与风险**：样本区间累计收益、CAGR、年化波动、夏普、索提诺、最大回撤、卡玛、胜率、最好/最差单日。
3. **风险贡献**：每只标的对组合年化波动的边际贡献 `wᵢ·(Σw)ᵢ / σₚ` 及其占比。**风险贡献之和等于组合年化波动率**；权重 10% 的股票可能贡献 30% 的风险——这是体检的核心。
4. **回撤画像**：最大回撤的峰值日、谷底日、是否修复及修复日，下跌用了几个交易日、修复用了几个交易日，以及当前是否仍在水中。
5. **集中度**：HHI、等效持仓数（1/HHI）、第一大权重、前三大权重之和。
6. **再平衡清单**：以当前市值为资金约束，给出每只标的应买/卖/不动的股数与金额；所有买入金额之和等于卖出金额之和（自融资），并给出双边换手率 Σ|Δw|。
7. **体检结论**：自动生成的中文要点（最大风险来源、集中度判断、回撤修复情况、换手提示）。

> 所有指标都基于历史样本，只描述过去。样本内最大夏普组合使用了全样本信息，存在前视偏差，仅是"如果按历史最优去配"的参考，不构成投资建议。XIRR 按实际天数/365 年化（闰年同理）。演示行情是上游附带的 2015–2017 年拆股调整后历史收盘价，仅用于演示计算，与现价不可比。

## 项目结构

```text
miniport/
├── miniport/
│   ├── cli.py              # argparse 中文命令行（新增）
│   ├── data.py             # 离线优先数据层：CSV / demo / 可选 live（新增）
│   ├── diagnose.py         # 体检计算与 Markdown 渲染（新增）
│   ├── performance.py      # 绩效指标与再平衡清单（上游 CLI 的配套模块，已修 bug）
│   ├── efficient_frontier.py   # 有效前沿与优化器（上游，去掉绘图）
│   ├── minimise_fun.py     # 优化目标函数（上游）
│   ├── quants.py           # 加权统计量（上游）
│   ├── returns.py          # 收益率类型（上游）
│   ├── screen.py           # 多因子打分（上游）
│   ├── xirr.py             # XIRR / 时间加权收益（上游）
│   ├── data_types.py / exceptions.py / type_utilities.py   # 类型与异常（上游）
│   └── demo/               # prices.csv + holdings.csv（新增）
├── tests/test_miniport.py  # 27 个测试（新增）
├── examples/sample_report.md
├── LICENSE                 # 本项目 MIT
├── NOTICE                  # 上游归属 + 许可证 + 修改清单
└── pyproject.toml
```

## 相对上游改了什么

- **重新定位**：从"在线拉美股做优化"变成"离线优先的组合体检报告工具"，新增 `checkup` / `demo` 与中文 Markdown 渲染。
- **依赖瘦身**：去掉 `matplotlib`、`click`、`rich` 与强制的 `yfinance`，命令行改用标准库 `argparse`，运行时只需 numpy / pandas / scipy / scikit-learn。
- **新增数据层**：任何价格 CSV、内置演示数据或可选在线行情三种来源统一走 `resolve_prices`；数据错误给中文提示并以退出码 2 结束。
- **修复上游缺陷**：优化器参数名写错导致 `target-return`/`target-vol` 报错；零变动持仓行被误标成"卖出"；蒙特卡洛日频收益与年化无风险利率口径不一致。
- **测试**：新增 27 个测试覆盖数据清洗、风险贡献恒等式、回撤峰谷修复日期、payload 一致性、Markdown 章节与全部 CLI 命令。

详细列表见 [NOTICE](NOTICE)。

## 开发

```bash
pip install -e ".[dev]"
pytest -q
```

## 许可证

本项目采用 [MIT License](LICENSE)。上游 FinQuant 与 portfolio-analysis 的 MIT 许可证文本及版权声明保留在 [NOTICE](NOTICE) 中。
