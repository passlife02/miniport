"""miniport · 迷你组合实验室.

A trimmed, offline-first derivative of portfolio-analysis (MIT), which itself
derives from FinQuant (MIT, (C) 2019 Frank Milthaler).  See NOTICE.
"""

from .data import (
    DataError,
    load_prices_csv,
    parse_weights,
    read_holdings,
    resolve_prices,
    value_holdings,
)
from .diagnose import (
    build_checkup,
    concentration,
    drawdown_analysis,
    render_markdown,
    risk_contribution,
)
from .performance import daily_returns, drift, equity_curve, metrics, rebalance_orders

__version__ = "0.1.0"

__all__ = [
    "DataError",
    "build_checkup",
    "concentration",
    "daily_returns",
    "drawdown_analysis",
    "drift",
    "equity_curve",
    "load_prices_csv",
    "metrics",
    "parse_weights",
    "read_holdings",
    "rebalance_orders",
    "render_markdown",
    "resolve_prices",
    "risk_contribution",
    "value_holdings",
]
