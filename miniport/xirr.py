"""Money-weighted and time-weighted returns.

``xirr`` solves for the annual rate that makes the net present value of dated
cash flows zero. ``twr`` chains sub-period returns so deposits and withdrawals
cannot flatter the result. The two disagree on purpose: one answers "what did
my money earn" and the other "what did the strategy earn".
"""

from __future__ import annotations

from datetime import date

from .performance import daily_returns


def _xnpv(rate: float, flows: list[tuple[date, float]]) -> float:
    if rate <= -1:
        return float("inf")
    t0 = flows[0][0]
    return sum(cf / (1.0 + rate) ** ((d - t0).days / 365.0) for d, cf in flows)


def xirr(flows: list[tuple[date, float]], guess: float = 0.1, tol: float = 1e-7) -> float:
    """Internal rate of return for dated cash flows.

    Newton first; if it wanders outside (-0.99, 10) or fails to converge, fall
    back to bisection on a bracketed interval.
    """
    if len(flows) < 2:
        raise ValueError("need at least two cash flows")
    ordered = sorted(flows, key=lambda p: p[0])
    has_pos = any(cf > 0 for _, cf in ordered)
    has_neg = any(cf < 0 for _, cf in ordered)
    if not (has_pos and has_neg):
        raise ValueError("cash flows need at least one inflow and one outflow")

    rate = guess
    for _ in range(100):
        npv = _xnpv(rate, ordered)
        # numerical derivative, robust for irregular dates
        h = 1e-6
        d = (_xnpv(rate + h, ordered) - _xnpv(rate - h, ordered)) / (2 * h)
        if abs(d) < 1e-12:
            break
        step = npv / d
        rate -= step
        if rate <= -0.9999:
            rate = -0.999
        if abs(step) < tol:
            return rate

    # bisection fallback
    lo, hi = -0.99, 10.0
    f_lo, f_hi = _xnpv(lo, ordered), _xnpv(hi, ordered)
    if f_lo * f_hi > 0:
        raise ValueError("no bracket for XIRR")
    for _ in range(200):
        mid = (lo + hi) / 2
        f_mid = _xnpv(mid, ordered)
        if abs(f_mid) < 1e-9:
            return mid
        if f_lo * f_mid < 0:
            hi, f_hi = mid, f_mid
        else:
            lo, f_lo = mid, f_mid
    return (lo + hi) / 2


def twr(flows: list[tuple[date, float]], values: dict[date, float]) -> float:
    """Time-weighted return from dated valuations and external cash flows.

    ``values`` maps each valuation date to the portfolio value on that date;
    ``flows`` are deposits (positive) and withdrawals (negative). Returns are
    chained between valuation dates after removing the cash flow of the period.
    """
    dates = sorted(values)
    if len(dates) < 2:
        raise ValueError("need at least two valuation dates")
    flow_map: dict[date, float] = {}
    for d, cf in flows:
        flow_map[d] = flow_map.get(d, 0.0) + cf

    growth = 1.0
    for i in range(1, len(dates)):
        v0, v1 = values[dates[i - 1]], values[dates[i]]
        cf = flow_map.get(dates[i], 0.0)
        if v0 == 0:
            continue
        growth *= (v1 - cf) / v0
    return growth - 1.0


def annualise(total_return: float, years: float) -> float:
    """Compound a period return to a yearly rate."""
    if years <= 0:
        return 0.0
    return (1.0 + total_return) ** (1.0 / years) - 1.0


def portfolio_xirr(cashflows: list[tuple[date, float]]) -> float:
    """Convenience wrapper used by the CLI."""
    return xirr(cashflows)


def twr_from_prices(prices, weights: dict[str, float]) -> float:
    """Time-weighted return of a fixed-weight portfolio from a price frame."""
    rets = daily_returns(prices, weights)
    return float((1.0 + rets).prod() - 1.0)
