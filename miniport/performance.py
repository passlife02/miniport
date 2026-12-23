"""Portfolio performance and rebalancing.

``performance`` answers "how did this portfolio actually do", ``rebalance``
answers "what do I have to trade to get back to target weights". Both work on a
plain weight vector plus a price history, so they run on live data or on a CSV.
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def daily_returns(prices: pd.DataFrame, weights: dict[str, float]) -> pd.Series:
    """Weighted daily portfolio returns from a price frame and a weight map."""
    cols = [c for c in prices.columns if c in weights]
    if not cols:
        raise ValueError("no overlap between the price columns and the weight map")
    w = np.array([weights[c] for c in cols], dtype=float)
    if w.sum() <= 0:
        raise ValueError("weights sum to zero")
    w = w / w.sum()
    rets = prices[cols].pct_change().dropna()
    return pd.Series(rets.to_numpy() @ w, index=rets.index, name="portfolio")


def equity_curve(rets: pd.Series, points: int = 60) -> list[dict]:
    """Equity and drawdown sampled to ``points`` for charting."""
    equity = (1.0 + rets).cumprod()
    dd = equity / equity.cummax() - 1.0
    n = len(equity)
    step = max(1, n // max(1, points))
    out = []
    for i in range(0, n, step):
        out.append({
            "date": str(equity.index[i])[:10],
            "equity": round(float(equity.iloc[i]), 4),
            "drawdown": round(float(dd.iloc[i]), 4),
        })
    if out and out[-1]["date"] != str(equity.index[-1])[:10]:
        out.append({"date": str(equity.index[-1])[:10],
                    "equity": round(float(equity.iloc[-1]), 4),
                    "drawdown": round(float(dd.iloc[-1]), 4)})
    return out


def metrics(rets: pd.Series, risk_free: float = 0.02, curve: bool = False) -> dict:
    """Total return, CAGR, volatility, Sharpe, Sortino, max drawdown, Calmar, hit rate."""
    if rets.empty:
        raise ValueError("no returns to measure")
    equity = (1.0 + rets).cumprod()
    years = len(rets) / 252
    total = float(equity.iloc[-1] - 1.0)
    cagr = float(equity.iloc[-1] ** (1 / years) - 1.0) if years > 0 else 0.0
    vol = float(rets.std(ddof=0) * np.sqrt(252))
    excess = rets - risk_free / 252
    sharpe = float(excess.mean() / rets.std(ddof=0) * np.sqrt(252)) if rets.std(ddof=0) else 0.0
    downside = rets[rets < 0]
    sortino = (
        float(excess.mean() / downside.std(ddof=0) * np.sqrt(252))
        if len(downside) > 1 and downside.std(ddof=0)
        else 0.0
    )
    peak = equity.cummax()
    drawdown = equity / peak - 1.0
    max_dd = float(drawdown.min())
    calmar = float(cagr / abs(max_dd)) if max_dd else 0.0
    hit = float((rets > 0).mean())

    payload = {
        "days": int(len(rets)),
        "years": round(years, 2),
        "total_return": round(total, 6),
        "cagr": round(cagr, 6),
        "volatility": round(vol, 6),
        "sharpe": round(sharpe, 4),
        "sortino": round(sortino, 4),
        "max_drawdown": round(max_dd, 6),
        "calmar": round(calmar, 4),
        "hit_rate": round(hit, 4),
        "best_day": round(float(rets.max()), 6),
        "worst_day": round(float(rets.min()), 6),
    }
    if curve:
        payload["equity"] = equity_curve(rets)
    return payload


def drawdown_series(rets: pd.Series) -> pd.Series:
    """Equity curve drawdown, useful for the site chart."""
    equity = (1.0 + rets).cumprod()
    return equity / equity.cummax() - 1.0


def rebalance_orders(
    weights: dict[str, float],
    target: dict[str, float],
    portfolio_value: float,
    prices: dict[str, float],
    min_trade: float = 0.0,
) -> list[dict]:
    """Trades that move ``weights`` to ``target`` for a portfolio of ``portfolio_value``.

    Returns one row per ticker with the current weight, target weight, the share
    delta (negative means sell) and the dollar value of the trade.
    """
    tickers = sorted(set(weights) | set(target))
    rows: list[dict] = []
    for t in tickers:
        cur_w = float(weights.get(t, 0.0))
        tgt_w = float(target.get(t, 0.0))
        price = float(prices.get(t, 0.0))
        delta_w = tgt_w - cur_w
        delta_value = delta_w * portfolio_value
        if price > 0:
            shares = delta_value / price
        else:
            shares = 0.0
        # miniport fix: the upstream marked a zero-delta line as "sell" when
        # min_trade was 0; flat positions are always "hold".
        if abs(delta_w) < 1e-9 or abs(delta_value) < min_trade:
            action = "hold"
            shares = 0.0
            delta_value = 0.0
        elif delta_w > 0:
            action = "buy"
        else:
            action = "sell"
        rows.append({
            "ticker": t,
            "current_weight": round(cur_w, 4),
            "target_weight": round(tgt_w, 4),
            "delta_weight": round(delta_w, 4),
            "action": action,
            "shares": round(shares, 3),
            "value": round(delta_value, 2),
            "price": round(price, 2),
        })
    rows.sort(key=lambda r: -abs(r["delta_weight"]))
    return rows


def drift(weights: dict[str, float], target: dict[str, float]) -> float:
    """Sum of absolute weight differences, the usual turnover measure."""
    tickers = set(weights) | set(target)
    return float(sum(abs(float(weights.get(t, 0.0)) - float(target.get(t, 0.0))) for t in tickers))
