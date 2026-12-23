"""miniport 命令行：体检、绩效、再平衡、优化、前沿、选股、相关性、XIRR、蒙特卡洛。

纯 argparse 实现（替代上游的 click + rich + yfinance 硬依赖），中文输出。
默认读取内置演示数据；用 ``--csv prices.csv`` 换成自己的价格表，或 ``--live`` 在线拉取。
"""

from __future__ import annotations

import argparse
import json
import sys
import unicodedata
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd

from . import __version__
from . import performance as perf
from . import screen as sc
from . import xirr as xi
from .data import (
    DEMO_HOLDINGS,
    DataError,
    parse_weights,
    read_holdings,
    require_universe,
    resolve_prices,
    value_holdings,
)
from .diagnose import build_checkup, money, render_markdown, write_text
from .efficient_frontier import EfficientFrontier

COMMON_HELP = "通用数据选项"


# --------------------------------------------------------------------------- output


def _dwidth(s: str) -> int:
    return sum(2 if unicodedata.east_asian_width(ch) in "WF" else 1 for ch in s)


def _pad(s: str, width: int, right: bool = False) -> str:
    gap = max(0, width - _dwidth(s))
    return (" " * gap + s) if right else (s + " " * gap)


def table(headers: list[str], rows: list[list[str]], right: set[int] | None = None) -> str:
    right = right or set()
    rows = [[str(c) for c in r] for r in rows]
    widths = [_dwidth(h) for h in headers]
    for r in rows:
        for i, c in enumerate(r):
            widths[i] = max(widths[i], _dwidth(c))
    fmt = lambda cells: "  ".join(_pad(c, widths[i], i in right) for i, c in enumerate(cells)).rstrip()
    lines = [fmt(headers), "  ".join("-" * w for w in widths)]
    lines += [fmt(r) for r in rows]
    return "\n".join(lines)


def _dump(payload: dict, path: str | None) -> None:
    if not path:
        return
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)

    def _default(o):  # numpy / pandas 标量兜底
        if isinstance(o, (np.floating, np.integer)):
            return o.item()
        if isinstance(o, np.ndarray):
            return o.tolist()
        if isinstance(o, (pd.Timestamp, date)):
            return str(o)
        raise TypeError(f"not JSON serialisable: {type(o)!r}")

    out.write_text(json.dumps(payload, indent=2, ensure_ascii=False, default=_default) + "\n", encoding="utf-8")
    print(f"JSON 已写入 {out}")


def _stats(prices: pd.DataFrame) -> tuple[pd.Series, pd.DataFrame]:
    """日频均值收益与日频协方差（优化器内部按 freq=252 年化）。"""
    rets = prices.pct_change().dropna()
    mean_returns = rets.mean().astype(float)
    mean_returns.index = [str(c) for c in mean_returns.index]
    cov = rets.cov().astype(float)
    cov.index = [str(c) for c in cov.index]
    cov.columns = [str(c) for c in cov.columns]
    return mean_returns, cov


def _fmt_weights(weights: pd.Series, top: float | None = None) -> str:
    items = [(str(t), float(w)) for t, w in weights.sort_values(ascending=False).items() if w > 0.0005]
    if not items:
        return "  （没有正权重）"
    top = top or max(w for _, w in items)
    rows = [[t, f"{w:.2%}", "█" * max(1, int(round(w / top * 30)))] for t, w in items]
    return table(["标的", "权重", ""], rows, right={1})


def _resolve(args) -> pd.DataFrame:
    names = [t.strip().upper() for t in getattr(args, "tickers", []) if t.strip()] or None
    return resolve_prices(names, csv=args.csv, live=args.live, years=args.years)


# --------------------------------------------------------------------------- checkup


def _run_checkup(rows: list[dict], args, title: str) -> None:
    tickers = [r["ticker"] for r in rows]
    prices = resolve_prices(tickers, csv=args.csv, live=args.live, years=args.years)
    valued = value_holdings(rows, prices)
    payload = build_checkup(valued, prices, risk_free=args.risk_free, target_method=args.target)
    text = render_markdown(payload, title=title)
    if getattr(args, "json_out", None):
        _dump(payload, args.json_out)
    if args.out:
        write_text(args.out, text)
        print(f"体检报告已写入 {args.out}")
        for v in payload["verdicts"]:
            print(f"  · {v}")
    else:
        print(text)


def cmd_checkup(args) -> None:
    rows = read_holdings(args.holdings)
    _run_checkup(rows, args, "组合体检报告")


def cmd_demo(args) -> None:
    rows = read_holdings(DEMO_HOLDINGS)
    _run_checkup(rows, args, "组合体检报告（内置演示数据 GOOG / AMZN / MCD / DIS · 2015-2017）")


# --------------------------------------------------------------------------- performance


def cmd_performance(args) -> None:
    spec = parse_weights(args.weights)
    prices = _resolve(args)
    if spec:
        missing = [k for k in spec if k not in prices.columns]
        if missing:
            raise DataError(f"权重里的 {', '.join(missing)} 没有价格数据")
        w = spec
    else:
        require_universe(prices)
        mean_returns, cov = _stats(prices)
        ef = EfficientFrontier(mean_returns, cov, risk_free_rate=args.risk_free)
        ef.maximum_sharpe_ratio()
        w = {str(k): float(v) for k, v in zip(mean_returns.index, ef.weights) if v > 0}
    rets = perf.daily_returns(prices, w)
    m = perf.metrics(rets, risk_free=args.risk_free)
    labels = [
        ("样本天数", "days", False), ("样本长度（年）", "years", False),
        ("累计收益", "total_return", True), ("年化收益 CAGR", "cagr", True),
        ("年化波动率", "volatility", True), ("夏普比率", "sharpe", False),
        ("索提诺比率", "sortino", False), ("最大回撤", "max_drawdown", True),
        ("卡玛比率", "calmar", False), ("上涨交易日占比", "hit_rate", True),
        ("最佳单日", "best_day", True), ("最差单日", "worst_day", True),
    ]
    rows = [[name, f"{m[key]:.2%}" if pct else f"{m[key]}"] for name, key, pct in labels]
    print(f"组合绩效 · {prices.index[0].date()} → {prices.index[-1].date()} · 无风险利率 {args.risk_free:.2%}")
    print(table(["指标", "数值"], rows, right={1}))
    print()
    print("使用的权重：")
    print(_fmt_weights(pd.Series(w, dtype=float)))
    payload = {
        "as_of": str(date.today()),
        "tickers": list(prices.columns),
        "weights": {k: round(float(v), 4) for k, v in w.items()},
        **m,
    }
    _dump(payload, args.json_out)


# --------------------------------------------------------------------------- rebalance


def cmd_rebalance(args) -> None:
    prices = _resolve(args)
    require_universe(prices)
    last = {str(t): float(prices[t].iloc[-1]) for t in prices.columns}
    current = parse_weights(args.weights) or {t: 1.0 / len(last) for t in last}
    bad = [k for k in current if k not in last]
    if bad:
        raise DataError(f"当前持仓里的 {', '.join(bad)} 没有价格数据")
    if args.target and args.target != "max-sharpe":
        target = parse_weights(args.target)
        bad = [k for k in target if k not in last]
        if bad:
            raise DataError(f"目标权重里的 {', '.join(bad)} 没有价格数据")
        label = "自定义目标"
    else:
        mean_returns, cov = _stats(prices)
        ef = EfficientFrontier(mean_returns, cov, risk_free_rate=args.risk_free)
        ef.maximum_sharpe_ratio()
        target = {str(k): float(v) for k, v in zip(mean_returns.index, ef.weights) if v > 0}
        label = "最大夏普组合"
    orders = perf.rebalance_orders(current, target, args.value, last, min_trade=args.min_trade)
    action_cn = {"buy": "买入", "sell": "卖出", "hold": "不动"}
    rows = [[r["ticker"], f"{r['current_weight']:.2%}", f"{r['target_weight']:.2%}",
             action_cn.get(r["action"], r["action"]), f"{r['shares']:+.3f}", money(r["value"])] for r in orders]
    print(f"再平衡清单 · 目标：{label} · 总市值 ${args.value:,.2f}")
    print(table(["标的", "现权重", "目标权重", "操作", "股数", "金额"], rows, right={1, 2, 4, 5}))
    print(f"\n双边换手率（Σ|Δw|）：{perf.drift(current, target):.2%}")
    payload = {
        "as_of": str(date.today()), "value": args.value, "current": current, "target": target,
        "target_label": label, "orders": orders, "turnover": round(perf.drift(current, target), 4),
    }
    _dump(payload, args.json_out)


# --------------------------------------------------------------------------- optimize


def cmd_optimize(args) -> None:
    prices = _resolve(args)
    require_universe(prices)
    mean_returns, cov = _stats(prices)
    ef = EfficientFrontier(mean_returns, cov, risk_free_rate=args.risk_free)
    if args.method == "max-sharpe":
        ef.maximum_sharpe_ratio()
        title = "最大夏普组合"
    elif args.method == "min-vol":
        ef.minimum_volatility()
        title = "最小波动组合"
    elif args.method == "target-return":
        if args.target is None:
            raise DataError("--method target-return 需要同时给 --target 0.15 这样的年化目标收益")
        ef.efficient_return(target=args.target)
        title = f"目标年化收益 {args.target:.2%} 下的最低风险组合"
    else:
        if args.target is None:
            raise DataError("--method target-vol 需要同时给 --target 0.18 这样的年化目标波动")
        ef.efficient_volatility(target=args.target)
        title = f"目标年化波动 {args.target:.2%} 下的最高收益组合"
    w = pd.Series(ef.weights, index=mean_returns.index)
    ret, vol, sharpe = ef.properties(verbose=False)
    print(title)
    print(_fmt_weights(w))
    print(f"\n预期年化收益 {ret:.2%} · 年化波动 {vol:.2%} · 夏普 {sharpe:.2f}")
    payload = {
        "as_of": str(date.today()), "tickers": list(mean_returns.index), "method": args.method,
        "target": args.target,
        "weights": {str(k): round(float(v), 4) for k, v in w.items() if v > 1e-6},
        "return": round(float(ret), 6), "volatility": round(float(vol), 6), "sharpe": round(float(sharpe), 4),
    }
    _dump(payload, args.json_out)


# --------------------------------------------------------------------------- frontier


def cmd_frontier(args) -> None:
    prices = _resolve(args)
    require_universe(prices)
    mean_returns, cov = _stats(prices)
    ef = EfficientFrontier(mean_returns, cov, risk_free_rate=args.risk_free)
    lo = float(mean_returns.min()) * ef.freq
    hi = float(mean_returns.max()) * ef.freq
    targets = np.linspace(lo, hi, max(2, args.points))
    curve = ef.efficient_frontier(targets=targets)
    pts = [(float(v), float(r)) for v, r in curve]
    # 只保留下包络：风险更高、收益更低的点被支配，不打印
    curve = [pr for pr in pts if not any(o[0] <= pr[0] and o[1] >= pr[1] and o != pr for o in pts)]
    curve.sort(key=lambda pr: pr[0])
    rows, payload_rows = [], []
    for vol, ret in curve:
        sharpe = (ret - args.risk_free) / vol if vol else 0.0
        rows.append([f"{vol:.2%}", f"{ret:.2%}", f"{sharpe:.2f}"])
        payload_rows.append({"volatility": round(vol, 6), "return": round(ret, 6), "sharpe": round(sharpe, 4)})
    print(f"有效前沿 · {len(prices.columns)} 只标的 · {len(rows)} 个非支配点")
    print(table(["年化波动", "预期年化收益", "夏普"], rows, right={0, 1, 2}))
    if payload_rows:
        best = max(payload_rows, key=lambda r: r["sharpe"])
        print(f"\n其中夏普最高：{best['sharpe']:.2f}，位于收益 {best['return']:.2%} / 波动 {best['volatility']:.2%}")
        _dump({"as_of": str(date.today()), "tickers": list(mean_returns.index), "curve": payload_rows, "best": best}, args.json_out)


# --------------------------------------------------------------------------- screen / correlation


def cmd_screen(args) -> None:
    prices = _resolve(args)
    rows = sc.rank(sc.compute(prices, risk_free=args.risk_free))
    if not rows:
        raise DataError("历史长度不够，没有任何标的能被打分（需要约一年以上数据）")
    show = rows[: args.top]
    out_rows = [[str(i), r.ticker, f"{r.score:.3f}", f"{r.ret_12m:+.1%}", f"{r.vol:.1%}",
                 f"{r.max_dd:.1%}", f"{r.sharpe:.2f}", "█" * max(1, int(round(r.score * 20)))] for i, r in enumerate(show, 1)]
    print(f"多因子打分 · 共 {len(rows)} 只 · 展示前 {len(show)} 只")
    print(table(["#", "标的", "综合分", "12月动量", "年化波动", "最大回撤", "夏普", "分数条"], out_rows, right={0, 2, 3, 4, 5, 6}))
    print("\n因子权重：" + " · ".join(f"{k} {v:.0%}" for k, v in sc.WEIGHTS.items()))
    _dump({"as_of": str(date.today()), "universe": len(rows), "weights": sc.WEIGHTS,
           "rows": [r.as_dict() for r in rows]}, args.json_out)


def cmd_correlation(args) -> None:
    prices = _resolve(args)
    prices = prices.iloc[:, :14]
    label, matrix = sc.correlation(prices)
    if not label:
        raise DataError("历史长度不够，算不出相关矩阵")
    headers = [""] + list(label)
    rows = [[n] + [f"{matrix[i][j]:.2f}" for j in range(len(label))] for i, n in enumerate(label)]
    print("日收益相关系数矩阵")
    print(table(headers, rows, right=set(range(1, len(label) + 1))))
    _dump({"as_of": str(date.today()), "labels": list(label), "matrix": matrix}, args.json_out)


# --------------------------------------------------------------------------- xirr / monte-carlo


def cmd_xirr(args) -> None:
    flows = []
    for line in Path(args.flows_csv).read_text(encoding="utf-8-sig").splitlines():
        parts = [x.strip() for x in line.replace(",", " ").split() if x.strip()]
        if len(parts) >= 2 and parts[0][:1].isdigit():
            try:
                flows.append((date.fromisoformat(parts[0]), float(parts[1])))
            except ValueError as exc:
                raise DataError(f"现金流这一行读不懂：{line}") from exc
    if len(flows) < 2:
        raise DataError("现金流 CSV 至少要有两行「日期,金额」")
    rate = xi.xirr(flows)
    print(f"XIRR（资金加权年化收益率）：{rate:.2%} · 共 {len(flows)} 笔现金流")
    _dump({"xirr": round(float(rate), 6), "flows": len(flows)}, args.json_out)


def cmd_monte_carlo(args) -> None:
    prices = _resolve(args)
    require_universe(prices)
    mean_returns, cov = _stats(prices)
    rng = np.random.default_rng(args.seed)
    n = len(mean_returns)
    w = rng.random((args.trials, n))
    w /= w.sum(axis=1, keepdims=True)
    mu = mean_returns.to_numpy() * 252
    sigma = cov.to_numpy() * 252
    rets = w @ mu
    vols = np.sqrt(np.einsum("ij,jk,ik->i", w, sigma, w))
    sharpes = (rets - args.risk_free) / np.where(vols == 0, np.nan, vols)
    best_i = int(np.nanargmax(sharpes))
    rows = [
        ["随机组合中最佳", f"{rets[best_i]:.2%}", f"{vols[best_i]:.2%}", f"{sharpes[best_i]:.2f}"],
        ["中位数", f"{np.median(rets):.2%}", f"{np.median(vols):.2%}", f"{np.nanmedian(sharpes):.2f}"],
    ]
    print(f"蒙特卡洛 · {args.trials:,} 个随机权重组合（种子 {args.seed}）· 年化口径")
    print(table(["", "年化收益", "年化波动", "夏普"], rows, right={1, 2, 3}))
    _dump({"as_of": str(date.today()), "tickers": list(mean_returns.index), "trials": args.trials,
           "seed": args.seed, "risk_free": args.risk_free,
           "best_sharpe": round(float(sharpes[best_i]), 4),
           "median_sharpe": round(float(np.nanmedian(sharpes)), 4)}, args.json_out)


# --------------------------------------------------------------------------- parser


def build_parser() -> argparse.ArgumentParser:
    common = argparse.ArgumentParser(add_help=False)
    g = common.add_argument_group(COMMON_HELP)
    g.add_argument("--csv", default=None, metavar="PATH", help="价格宽表 CSV（第一列日期，其余列标的）；省略则用内置演示数据")
    g.add_argument("--live", action="store_true", help="用 Yahoo Finance 在线拉取（需要 pip install yfinance，且给出股票代码）")
    g.add_argument("--years", type=int, default=3, help="在线拉取的年数（默认 3）")
    g.add_argument("--risk-free", type=float, default=0.02, help="无风险利率（默认 0.02）")
    g.add_argument("--json", dest="json_out", default=None, metavar="PATH", help="把同一份数字写成 JSON")

    parser = argparse.ArgumentParser(
        prog="miniport", description="miniport · 迷你组合实验室：离线优先的体检 / 再平衡 / 有效前沿命令行",
        epilog="示例：miniport demo   或   miniport checkup my_holdings.csv --csv prices.csv -o report.md",
    )
    parser.add_argument("--version", action="version", version=f"miniport {__version__}")
    sub = parser.add_subparsers(dest="command", metavar="<命令>")
    sub.required = True

    p = sub.add_parser("demo", parents=[common], help="用内置演示持仓和演示行情生成一份体检报告")
    p.add_argument("--target", choices=["max-sharpe", "equal", "none"], default="max-sharpe")
    p.add_argument("-o", "--out", default=None, metavar="REPORT.md", help="写入 Markdown 文件而不是打印")
    p.set_defaults(func=cmd_demo)

    p = sub.add_parser("checkup", parents=[common], help="持仓 CSV → 中文 Markdown 体检报告（旗舰命令）")
    p.add_argument("holdings", help="持仓 CSV，列：ticker,shares[,cost]")
    p.add_argument("--target", choices=["max-sharpe", "equal", "none"], default="max-sharpe", help="再平衡目标（默认 max-sharpe）")
    p.add_argument("-o", "--out", default=None, metavar="REPORT.md", help="写入 Markdown 文件而不是打印全文")
    p.set_defaults(func=cmd_checkup)

    p = sub.add_parser("performance", parents=[common], help="组合绩效：CAGR、波动、夏普、索提诺、最大回撤、卡玛…")
    p.add_argument("tickers", nargs="*", help="股票代码（省略=数据中的全部标的）")
    p.add_argument("--weights", default=None, help="TICKER:权重 逗号分隔；省略=最大夏普组合")
    p.set_defaults(func=cmd_performance)

    p = sub.add_parser("rebalance", parents=[common], help="再平衡：从当前权重到目标权重的买卖股数与金额")
    p.add_argument("tickers", nargs="*")
    p.add_argument("--value", type=float, default=100000.0, help="组合总市值（默认 100000）")
    p.add_argument("--weights", default=None, help="当前权重 TICKER:权重；省略=等权")
    p.add_argument("--target", default=None, help="目标权重 TICKER:权重；省略=max-sharpe 组合")
    p.add_argument("--min-trade", type=float, default=0.0, help="金额小于该值的交易标记为不动")
    p.set_defaults(func=cmd_rebalance)

    p = sub.add_parser("optimize", parents=[common], help="组合优化：最大夏普 / 最小波动 / 目标收益 / 目标波动")
    p.add_argument("tickers", nargs="*")
    p.add_argument("--method", choices=["max-sharpe", "min-vol", "target-return", "target-vol"], default="max-sharpe")
    p.add_argument("--target", type=float, default=None, help="target-return 给年化收益（0.15），target-vol 给年化波动（0.18）")
    p.set_defaults(func=cmd_optimize)

    p = sub.add_parser("frontier", parents=[common], help="有效前沿：风险与收益的取舍曲线（只打印非支配点）")
    p.add_argument("tickers", nargs="*")
    p.add_argument("--points", type=int, default=12, help="目标收益网格点数（默认 12）")
    p.set_defaults(func=cmd_frontier)

    p = sub.add_parser("screen", parents=[common], help="多因子选股：动量 / 趋势 / 低波 / 回撤 / 夏普的截面百分位")
    p.add_argument("tickers", nargs="*")
    p.add_argument("--top", type=int, default=15)
    p.set_defaults(func=cmd_screen)

    p = sub.add_parser("correlation", parents=[common], help="日收益相关矩阵（最多 14 只）")
    p.add_argument("tickers", nargs="*")
    p.set_defaults(func=cmd_correlation)

    p = sub.add_parser("xirr", parents=[common], help="根据日期+金额的现金流算资金加权年化收益率 XIRR")
    p.add_argument("flows_csv", help="每行：YYYY-MM-DD,金额（投入为负、取出为正）")
    p.set_defaults(func=cmd_xirr)

    p = sub.add_parser("monte-carlo", parents=[common], help="蒙特卡洛：随机权重组合的收益/波动/夏普分布")
    p.add_argument("tickers", nargs="*")
    p.add_argument("--trials", type=int, default=20000)
    p.add_argument("--seed", type=int, default=7)
    p.set_defaults(func=cmd_monte_carlo)
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    try:
        args.func(args)
    except (DataError, ValueError, OSError) as exc:
        print(f"miniport: {exc}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
