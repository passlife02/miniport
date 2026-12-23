"""Multi-factor screening.

Ranking a universe is the part every spreadsheet gets wrong: factors live on
different scales, so they are converted to cross-sectional percentiles before
they are combined. That keeps one noisy factor from dominating the score and
makes the output explainable line by line.

Factors, all computed from the same price frame:

``momentum``    12 month return, skipping the most recent month
``trend``       share of the last 200 sessions above the 50 day average
``low_vol``     inverse of annualised volatility
``drawdown``    inverse of the maximum drawdown
``sharpe``      excess return per unit of risk

The composite is the mean percentile. Sign is handled so that higher is always
better, and every factor keeps its own percentile in the output.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
import pandas as pd

FACTORS = ("momentum", "trend", "low_vol", "drawdown", "sharpe")
WEIGHTS = {"momentum": 0.25, "trend": 0.15, "low_vol": 0.20, "drawdown": 0.20, "sharpe": 0.20}


@dataclass
class ScreenRow:
    ticker: str
    score: float
    momentum: float
    trend: float
    low_vol: float
    drawdown: float
    sharpe: float
    ret_12m: float
    vol: float
    max_dd: float
    price: float
    pct_momentum: float = 0.0
    pct_trend: float = 0.0
    pct_low_vol: float = 0.0
    pct_drawdown: float = 0.0
    pct_sharpe: float = 0.0

    def as_dict(self) -> dict:
        return asdict(self)


def _drawdown(series: pd.Series) -> float:
    peak = series.cummax()
    return float((series / peak - 1.0).min())


def compute(prices: pd.DataFrame, risk_free: float = 0.02) -> list[ScreenRow]:
    """Factor values per ticker, before ranking."""
    rows: list[ScreenRow] = []
    for t in prices.columns:
        px = prices[t].dropna()
        if len(px) < 260:
            continue
        rets = px.pct_change().dropna()
        # 12 month momentum, skipping the last 21 sessions to avoid short-term reversal
        if len(px) > 273:
            momentum = float(px.iloc[-22] / px.iloc[-273] - 1.0)
        else:
            momentum = float(px.iloc[-22] / px.iloc[0] - 1.0)
        ma50 = px.rolling(50).mean()
        recent = px.tail(200)
        trend = float((recent > ma50.tail(200)).mean())
        vol = float(rets.std(ddof=0) * np.sqrt(252))
        mdd = _drawdown(px)
        excess = rets - risk_free / 252
        sharpe = float(excess.mean() / rets.std(ddof=0) * np.sqrt(252)) if rets.std(ddof=0) else 0.0
        rows.append(ScreenRow(
            ticker=str(t),
            score=0.0,
            momentum=momentum,
            trend=trend,
            low_vol=-vol,
            drawdown=mdd,          # negative; closer to zero is better
            sharpe=sharpe,
            ret_12m=float(px.iloc[-1] / px.iloc[-253] - 1.0) if len(px) > 253 else float(px.iloc[-1] / px.iloc[0] - 1.0),
            vol=vol,
            max_dd=mdd,
            price=float(px.iloc[-1]),
        ))
    return rows


def rank(rows: list[ScreenRow]) -> list[ScreenRow]:
    """Convert every factor to a percentile and combine."""
    if not rows:
        return rows
    frame = pd.DataFrame([r.as_dict() for r in rows])
    for f in FACTORS:
        frame[f"pct_{f}"] = frame[f].rank(pct=True, method="average")
    frame["score"] = sum(frame[f"pct_{f}"] * WEIGHTS[f] for f in FACTORS)
    out = []
    for _, r in frame.sort_values("score", ascending=False).iterrows():
        out.append(ScreenRow(
            ticker=str(r["ticker"]),
            score=float(r["score"]),
            momentum=float(r["momentum"]),
            trend=float(r["trend"]),
            low_vol=float(r["low_vol"]),
            drawdown=float(r["drawdown"]),
            sharpe=float(r["sharpe"]),
            ret_12m=float(r["ret_12m"]),
            vol=float(r["vol"]),
            max_dd=float(r["max_dd"]),
            price=float(r["price"]),
            pct_momentum=float(r["pct_momentum"]),
            pct_trend=float(r["pct_trend"]),
            pct_low_vol=float(r["pct_low_vol"]),
            pct_drawdown=float(r["pct_drawdown"]),
            pct_sharpe=float(r["pct_sharpe"]),
        ))
    return out


def correlation(prices: pd.DataFrame) -> tuple[list[str], list[list[float]]]:
    """Correlation matrix of daily returns, ready for a heatmap."""
    rets = prices.pct_change().dropna()
    if rets.empty:
        return [], []
    corr = rets.corr().round(3)
    names = [str(c) for c in corr.columns]
    return names, corr.to_numpy().tolist()
