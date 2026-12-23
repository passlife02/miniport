"""离线优先的数据层：CSV、内置演示数据，或可选的 Yahoo Finance 在线行情。

这是 miniport 相对上游 portfolio-analysis 新增的模块。上游每个命令都直接调用
yfinance；这里把「取价格」抽成独立一层，让同一套分析可以跑在任意 CSV 上，
也能在没有网络时用内置的 2015-2017 演示数据复现。
"""

from __future__ import annotations

from datetime import date, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

DEMO_DIR = Path(__file__).resolve().parent / "demo"
DEMO_PRICES = DEMO_DIR / "prices.csv"
DEMO_HOLDINGS = DEMO_DIR / "holdings.csv"
MIN_ROWS = 60


class DataError(ValueError):
    """数据不足或格式不对时抛出，CLI 会把它转成一行中文错误信息。"""


def _clean_prices(df: pd.DataFrame) -> pd.DataFrame:
    if df is None or df.empty:
        raise DataError("没有读到任何价格数据")
    df = df.copy()
    df.index = pd.to_datetime(df.index, errors="coerce")
    df = df[df.index.notna()]
    if df.empty:
        raise DataError("日期列无法解析")
    df = df[~df.index.duplicated(keep="last")].sort_index()
    out = pd.DataFrame(index=df.index)
    for col in df.columns:
        name = str(col).strip()
        if name and name.lower() not in {"nan", "none"}:
            out[name] = pd.to_numeric(df[col], errors="coerce")
    out = out.dropna(axis=1, how="all")
    if out.empty:
        raise DataError("价格表里没有可用的数值列")
    out = out.ffill().dropna()
    if len(out) < MIN_ROWS:
        raise DataError(f"有效交易日只有 {len(out)} 天，至少需要 {MIN_ROWS} 天")
    if (out <= 0).any().any():
        raise DataError("价格必须为正数")
    out.index.name = "date"
    return out


def load_prices_csv(path: str | Path) -> pd.DataFrame:
    """读取宽表 CSV：第一列日期，其余每列一个标的最新价/收盘价。"""
    p = Path(path)
    if not p.exists():
        raise DataError(f"找不到价格文件：{p}")
    try:
        raw = pd.read_csv(p, encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw = pd.read_csv(p, encoding="gbk")
    if raw.shape[1] < 2:
        raise DataError("价格 CSV 至少要有日期列和一个价格列")
    raw = raw.set_index(raw.columns[0])
    prices = _clean_prices(raw)
    prices.columns = [c.upper() for c in prices.columns]
    return prices


def fetch_live(tickers: list[str], years: int = 3) -> pd.DataFrame:
    """可选：从 Yahoo Finance 拉复权收盘价（需要 pip install yfinance）。"""
    try:
        import yfinance as yf
    except ImportError as exc:  # pragma: no cover - 取决于环境
        raise DataError("在线行情需要先安装 yfinance：pip install yfinance") from exc
    if not tickers:
        raise DataError("在线模式必须给出股票代码，例如 miniport performance AAPL MSFT KO --live")
    end = date.today() + timedelta(days=1)
    start = end - timedelta(days=365 * years + 10)
    df = yf.download(
        tickers=tickers,
        start=start.isoformat(),
        end=end.isoformat(),
        auto_adjust=True,
        progress=False,
        group_by="column",
        threads=True,
    )
    if df is None or df.empty:
        raise DataError("Yahoo Finance 没有返回任何行情")
    if isinstance(df.columns, pd.MultiIndex):
        if "Close" not in df.columns.get_level_values(0):
            raise DataError("行情里没有 Close 列")
        close = df["Close"]
    else:
        close = df[["Close"]]
        close.columns = tickers[:1]
    close = close.dropna(how="all").ffill()
    if close.shape[1] == 1:
        close.columns = [tickers[0]]
    missing = [t for t in tickers if t not in close.columns]
    if missing:
        raise DataError("没有取到这些代码的行情：" + ", ".join(missing))
    close = close[tickers].dropna()
    return _clean_prices(close)


def resolve_prices(
    tickers: list[str] | None = None,
    csv: str | Path | None = None,
    live: bool = False,
    years: int = 3,
) -> pd.DataFrame:
    """按 --csv → --live → 内置演示数据的顺序取价格，并按需筛列。"""
    names = [t.strip().upper() for t in (tickers or []) if t and t.strip()]
    if csv:
        prices = load_prices_csv(csv)
    elif live:
        prices = fetch_live(names, years=years)
    else:
        prices = load_prices_csv(DEMO_PRICES)
    if names:
        missing = [n for n in names if n not in prices.columns]
        if missing:
            available = ", ".join(prices.columns)
            raise DataError(f"价格数据里没有 {', '.join(missing)}（可用：{available}）")
        prices = prices[names]
    if prices.shape[1] == 0:
        raise DataError("没有可分析的标的")
    return prices


def require_universe(prices: pd.DataFrame, minimum: int = 2) -> None:
    if prices.shape[1] < minimum:
        raise DataError(f"这个命令至少需要 {minimum} 只标的，当前只有 {prices.shape[1]} 只")


def parse_weights(spec: str | None) -> dict[str, float]:
    """解析 ``GOOG:0.4,AMZN:0.6`` 形式的权重。"""
    if not spec:
        return {}
    out: dict[str, float] = {}
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        ticker, sep, value = part.partition(":")
        if not sep or not ticker.strip() or not value.strip():
            raise DataError("权重格式应为 TICKER:数值，用逗号分隔，例如 GOOG:0.6,AMZN:0.4")
        try:
            out[ticker.strip().upper()] = float(value)
        except ValueError as exc:
            raise DataError(f"权重不是数字：{part}") from exc
    if any(v < 0 for v in out.values()):
        raise DataError("权重不能为负")
    if sum(out.values()) <= 0:
        raise DataError("权重之和必须大于 0")
    return out


def normalize(weights: dict[str, float]) -> dict[str, float]:
    total = float(sum(weights.values()))
    if total <= 0:
        raise DataError("权重之和必须大于 0")
    return {k: float(v) / total for k, v in weights.items()}


def read_holdings(path: str | Path) -> list[dict]:
    """读取持仓 CSV：必须含 ticker、shares 两列，cost（成本价）可选。"""
    p = Path(path)
    if not p.exists():
        raise DataError(f"找不到持仓文件：{p}")
    try:
        raw = pd.read_csv(p, encoding="utf-8-sig")
    except UnicodeDecodeError:
        raw = pd.read_csv(p, encoding="gbk")
    raw.columns = [str(c).strip().lower() for c in raw.columns]
    if "ticker" not in raw.columns or "shares" not in raw.columns:
        raise DataError("持仓 CSV 需要 ticker 和 shares 两列（cost 列可选）")
    rows: list[dict] = []
    for i, rec in raw.iterrows():
        ticker = str(rec["ticker"]).strip().upper()
        if not ticker or ticker == "NAN":
            continue
        try:
            shares = float(rec["shares"])
            cost = float(rec["cost"]) if "cost" in raw.columns and pd.notna(rec["cost"]) else None
        except (TypeError, ValueError) as exc:
            raise DataError(f"第 {i + 2} 行的 shares/cost 不是数字") from exc
        if not np.isfinite(shares) or shares <= 0:
            raise DataError(f"第 {i + 2} 行的 shares 必须大于 0")
        if cost is not None and (not np.isfinite(cost) or cost < 0):
            raise DataError(f"第 {i + 2} 行的 cost 不合法")
        rows.append({"ticker": ticker, "shares": shares, "cost": cost})
    if not rows:
        raise DataError("持仓文件是空的")
    merged: dict[str, dict] = {}
    for r in rows:
        t = r["ticker"]
        if t in merged:
            old = merged[t]
            total_sh = old["shares"] + r["shares"]
            if old["cost"] is not None and r["cost"] is not None:
                cost = (old["shares"] * old["cost"] + r["shares"] * r["cost"]) / total_sh
            else:
                cost = None
            merged[t] = {"ticker": t, "shares": total_sh, "cost": cost}
        else:
            merged[t] = dict(r)
    return list(merged.values())


def value_holdings(rows: list[dict], prices: pd.DataFrame) -> dict:
    """按最新收盘价给持仓估值，返回逐项明细、权重和总市值。"""
    missing = [r["ticker"] for r in rows if r["ticker"] not in prices.columns]
    if missing:
        available = ", ".join(prices.columns)
        raise DataError(f"持仓里的 {', '.join(missing)} 没有对应价格（可用：{available}）")
    last = prices.iloc[-1]
    details = []
    total = 0.0
    for r in rows:
        price = float(last[r["ticker"]])
        market_value = r["shares"] * price
        total += market_value
        details.append({
            "ticker": r["ticker"],
            "shares": r["shares"],
            "price": price,
            "market_value": market_value,
            "cost": r["cost"],
        })
    if total <= 0:
        raise DataError("持仓总市值为零")
    for d in details:
        d["weight"] = d["market_value"] / total
        if d["cost"] is not None:
            d["cost_value"] = d["shares"] * d["cost"]
            d["pnl"] = d["market_value"] - d["cost_value"]
            d["pnl_pct"] = (d["price"] / d["cost"] - 1.0) if d["cost"] else None
    details.sort(key=lambda d: -d["market_value"])
    weights = {d["ticker"]: d["weight"] for d in details}
    return {"details": details, "weights": weights, "value": total}
