"""组合体检：把收益、风险、回撤和再平衡拼成一份可读的报告。

``miniport.diagnose`` 是相对上游新增的模块。核心计算尽量只做「可复现的算术」：

* ``risk_contribution``  —— 边际风险贡献（谁在真正贡献波动）
* ``concentration``      —— HHI 集中度与等效持仓数
* ``drawdown_analysis``  —— 最大回撤的峰、谷、修复日期与水下时长
* ``build_checkup``      —— 汇总成结构化 payload
* ``render_markdown``    —— 把 payload 渲染成中文 Markdown 体检报告
"""

from __future__ import annotations

from datetime import date

import numpy as np
import pandas as pd

from . import performance as perf
from .efficient_frontier import EfficientFrontier

TRADING_DAYS = 252


# --------------------------------------------------------------------------- risk


def risk_contribution(weights: dict[str, float], cov: pd.DataFrame) -> pd.DataFrame:
    """各标的对组合年化波动的贡献。

    组合方差 ``σ² = wᵀΣw``，边际贡献 ``∂σ/∂wᵢ = (Σw)ᵢ / σ``，风险贡献
    ``RCᵢ = wᵢ·(Σw)ᵢ / σ``，且 ``Σ RCᵢ = σ``；``risk_pct = RCᵢ / σ`` 之和为 1。
    传入的 ``cov`` 应为日频协方差；这里内部年化（×252 再开方）。
    """
    names = [n for n in cov.columns if n in weights]
    if not names:
        raise ValueError("权重与协方差矩阵没有交集")
    w = np.array([float(weights[n]) for n in names], dtype=float)
    if w.sum() <= 0:
        raise ValueError("权重之和必须大于 0")
    w = w / w.sum()
    sigma = cov.loc[names, names].astype(float).to_numpy()
    marginal_daily = sigma @ w
    var_daily = float(w @ marginal_daily)
    vol_daily = float(np.sqrt(max(var_daily, 0.0)))
    comp_annual = w * marginal_daily * TRADING_DAYS  # 年化方差贡献
    total_var_annual = float(comp_annual.sum())
    if abs(total_var_annual) < 1e-18:
        pct = np.zeros_like(w)
        comp_ann = np.zeros_like(w)
    else:
        pct = comp_annual / total_var_annual
        comp_ann = comp_annual / max(vol_daily * np.sqrt(TRADING_DAYS), 1e-18)
    out = pd.DataFrame({
        "weight": w,
        "marginal_vol": marginal_daily * np.sqrt(TRADING_DAYS),
        "risk_contribution": comp_ann,
        "risk_pct": pct,
    }, index=names)
    out.attrs["annual_volatility"] = vol_daily * np.sqrt(TRADING_DAYS)
    return out


def concentration(weights: dict[str, float]) -> dict:
    w = np.array([float(v) for v in weights.values() if v > 0], dtype=float)
    if w.size == 0 or w.sum() <= 0:
        return {"hhi": 0.0, "effective_holdings": 0.0, "top_weight": 0.0, "top3_weight": 0.0}
    w = np.sort(w / w.sum())[::-1]
    hhi = float((w ** 2).sum())
    return {
        "hhi": round(hhi, 4),
        "effective_holdings": round(1.0 / hhi, 2) if hhi > 0 else 0.0,
        "top_weight": round(float(w[0]), 4),
        "top3_weight": round(float(w[:3].sum()), 4),
    }


def drawdown_analysis(rets: pd.Series) -> dict:
    """最大回撤画像：峰值日、谷底日、是否修复、修复用了多少个交易日。"""
    if rets.empty:
        raise ValueError("没有可分析收益序列")
    equity = (1.0 + rets).cumprod()
    peak = equity.cummax()
    dd = equity / peak - 1.0
    trough = dd.idxmin()
    peak_date = equity.loc[:trough].idxmax()
    trough_date = trough
    peak_value = float(equity.loc[peak_date])
    max_dd = float(dd.loc[trough])
    after = equity.loc[trough:]
    recovered = after[after >= peak_value * (1 - 1e-12)]
    recovery_date = recovered.index[0] if len(recovered) else None
    to_trough = int(len(equity.loc[peak_date:trough]) - 1)
    if recovery_date is not None:
        recovery_sessions = int(len(equity.loc[trough:recovery_date]) - 1)
    else:
        recovery_sessions = None
    return {
        "max_drawdown": round(max_dd, 6),
        "peak_date": str(pd.Timestamp(peak_date).date()),
        "trough_date": str(pd.Timestamp(trough_date).date()),
        "recovery_date": str(pd.Timestamp(recovery_date).date()) if recovery_date is not None else None,
        "recovered": recovery_date is not None,
        "decline_sessions": to_trough,
        "recovery_sessions": recovery_sessions,
        "underwater_sessions": None if recovery_date is not None else int(len(equity.loc[trough:]) - 1),
        "current_drawdown": round(float(dd.iloc[-1]), 6),
    }


# --------------------------------------------------------------------------- targets


def max_sharpe_target(prices: pd.DataFrame, risk_free: float = 0.02) -> dict | None:
    """在价格表的全部标的上求最大夏普权重；求解失败返回 None。"""
    rets = prices.pct_change().dropna()
    if prices.shape[1] < 2 or len(rets) < 30:
        return None
    mean_returns = rets.mean().astype(float)
    mean_returns.index = [str(c) for c in mean_returns.index]
    cov = rets.cov().astype(float)
    cov.index = [str(c) for c in cov.index]
    cov.columns = [str(c) for c in cov.columns]
    try:
        ef = EfficientFrontier(mean_returns, cov, risk_free_rate=risk_free)
        ef.maximum_sharpe_ratio()
        raw = np.clip(np.asarray(ef.weights, dtype=float), 0.0, None)
        if raw.sum() <= 0:
            return None
        raw = raw / raw.sum()
        weights = {str(k): float(v) for k, v in zip(mean_returns.index, raw) if v > 5e-4}
        total = sum(weights.values())
        weights = {k: v / total for k, v in weights.items()}
        expected_return, volatility, sharpe = ef.properties(verbose=False)
        return {
            "method": "max-sharpe",
            "weights": weights,
            "expected_return": round(float(expected_return), 6),
            "volatility": round(float(volatility), 6),
            "sharpe": round(float(sharpe), 4),
        }
    except Exception:  # 优化器不收敛（例如全为负收益）时报告里就不给目标
        return None


# --------------------------------------------------------------------------- payload


def build_checkup(
    valued: dict,
    prices: pd.DataFrame,
    risk_free: float = 0.02,
    target_method: str = "max-sharpe",
) -> dict:
    """汇总体检所需的全部数字，返回可直接 JSON 序列化的 payload。"""
    weights: dict[str, float] = valued["weights"]
    names = list(weights)
    px = prices[names]
    rets = perf.daily_returns(px, weights)
    m = perf.metrics(rets, risk_free=risk_free)
    daily_cov = px.pct_change().dropna().cov(ddof=0).astype(float)  # 与 performance.metrics 的 ddof=0 口径一致
    rc = risk_contribution(weights, daily_cov)
    risk_rows = [{
        "ticker": str(idx),
        "weight": round(float(row["weight"]), 4),
        "marginal_vol": round(float(row["marginal_vol"]), 4),
        "risk_contribution": round(float(row["risk_contribution"]), 4),
        "risk_pct": round(float(row["risk_pct"]), 4),
    } for idx, row in rc.iterrows()]
    dd = drawdown_analysis(rets)
    conc = concentration(weights)
    last = {t: float(px[t].iloc[-1]) for t in names}

    target = None
    orders: list[dict] = []
    turnover = 0.0
    if target_method == "max-sharpe":
        target = max_sharpe_target(prices, risk_free=risk_free)
    elif target_method == "equal":
        target = {"method": "equal", "weights": {t: 1.0 / len(names) for t in names}}
    if target is not None:
        orders = perf.rebalance_orders(weights, target["weights"], valued["value"], last)
        turnover = perf.drift(weights, target["weights"])

    payload = {
        "tool": "miniport",
        "generated_on": str(date.today()),
        "data_range": {
            "start": str(pd.Timestamp(prices.index[0]).date()),
            "end": str(pd.Timestamp(prices.index[-1]).date()),
            "sessions": int(len(prices)),
        },
        "risk_free": risk_free,
        "value": round(valued["value"], 2),
        "holdings": [{
            "ticker": d["ticker"],
            "shares": round(d["shares"], 4),
            "price": round(d["price"], 4),
            "market_value": round(d["market_value"], 2),
            "weight": round(d["weight"], 4),
            "cost": None if d.get("cost") is None else round(d["cost"], 4),
            "pnl": None if d.get("pnl") is None else round(d["pnl"], 2),
            "pnl_pct": None if d.get("pnl_pct") is None else round(d["pnl_pct"], 4),
        } for d in valued["details"]],
        "weights": {k: round(v, 6) for k, v in weights.items()},
        "metrics": m,
        "risk_contributions": risk_rows,
        "annual_volatility": round(float(rc.attrs["annual_volatility"]), 6),
        "concentration": conc,
        "drawdown": dd,
        "target": target,
        "orders": orders,
        "turnover": round(float(turnover), 4),
    }
    payload["verdicts"] = verdicts(payload)
    return payload


def verdicts(p: dict) -> list[str]:
    """把数字翻译成几条普通话结论（规则透明，可自行修改）。"""
    out: list[str] = []
    m, conc, dd, rc = p["metrics"], p["concentration"], p["drawdown"], p["risk_contributions"]
    top = max(rc, key=lambda r: r["risk_pct"]) if rc else None
    if top is not None:
        gap = top["risk_pct"] - top["weight"]
        if gap >= 0.15:
            out.append(
                f"风险明显集中在 {top['ticker']}：权重 {top['weight']:.1%}，却贡献了 {top['risk_pct']:.1%} 的组合波动，风险占比高出权重 {gap:.1%}。"
            )
        elif top["risk_pct"] >= 0.40:
            tail = "风险占比与权重基本匹配" if gap < 0.05 else f"风险占比高于权重 {gap:.1%}"
            out.append(f"{top['ticker']} 是最大的单一风险来源：权重 {top['weight']:.1%}、风险占比 {top['risk_pct']:.1%}，{tail}。")
        elif gap > 0.05:
            out.append(f"{top['ticker']} 的风险占比（{top['risk_pct']:.1%}）高于其权重（{top['weight']:.1%}），是主要波动来源。")
        else:
            out.append("各标的的风险占比与权重差距不大，组合没有明显的单一风险源。")
    if conc["hhi"] >= 0.40:
        out.append(f"持仓高度集中：HHI {conc['hhi']:.2f}，等效持仓仅 {conc['effective_holdings']:.1f} 只，第一大持仓占 {conc['top_weight']:.1%}。")
    elif conc["hhi"] >= 0.25:
        out.append(f"持仓中度集中：HHI {conc['hhi']:.2f}，等效持仓 {conc['effective_holdings']:.1f} 只。")
    else:
        out.append(f"持仓较分散：HHI {conc['hhi']:.2f}，等效持仓 {conc['effective_holdings']:.1f} 只。")
    out.append(
        f"样本期内年化收益 {m['cagr']:+.2%}、年化波动 {m['volatility']:.2%}、夏普 {m['sharpe']:.2f}；"
        f"最大回撤 {m['max_drawdown']:.2%}（{dd['peak_date']} → {dd['trough_date']}）。"
    )
    if dd["recovered"]:
        out.append(f"该回撤在 {dd['recovery_date']} 修复，谷底到新高用了 {dd['recovery_sessions']} 个交易日。")
    else:
        out.append(f"截至样本末仍未修复，已在水下 {dd['underwater_sessions']} 个交易日，当前回撤 {dd['current_drawdown']:.2%}。")
    if p["target"] is not None:
        t = p["target"]
        label = "最大夏普组合" if t["method"] == "max-sharpe" else "等权组合"
        out.append(f"若以{label}为目标，双边换手率 {p['turnover']:.2%}；具体买卖见再平衡清单。")
        if t.get("sharpe") is not None and m["sharpe"] < 0:
            out.append(f"注意：当前组合样本期夏普为负，最大夏普目标是在同一段历史里用样本均值估计的。")
    else:
        out.append("风险模型未能求出最大夏普目标（通常是历史收益全为负或样本太短），本次只做体检、不给调仓清单。")
    return out


# --------------------------------------------------------------------------- markdown


def money(value: float) -> str:
    """带符号的金额：+$1,234.50 / -$1,234.50。"""
    sign = "-" if value < 0 else "+"
    return f"{sign}${abs(value):,.2f}"

def _bar(value: float, scale: float, width: int = 24) -> str:
    filled = int(round(max(0.0, value) / scale * width)) if scale > 0 else 0
    return "█" * max(0, min(width, filled))


def render_markdown(p: dict, title: str = "组合体检报告") -> str:
    m, dd, conc, dtr = p["metrics"], p["drawdown"], p["concentration"], p["data_range"]
    L: list[str] = []
    L.append(f"# {title} · miniport")
    L.append("")
    L.append(f"> 数据区间 {dtr['start']} → {dtr['end']} · {dtr['sessions']} 个交易日 · 无风险利率 {p['risk_free']:.2%} · 报告生成 {p['generated_on']}")
    L.append("")
    L.append(f"**组合总市值：${p['value']:,.2f}**")
    L.append("")

    L.append("## 一、资产与权重")
    L.append("")
    has_cost = any(h["cost"] is not None for h in p["holdings"])
    if has_cost:
        L.append("| 标的 | 持仓数量 | 最新价 | 市值 | 权重 | 成本价 | 浮动盈亏 | 收益率 |")
        L.append("|---|---:|---:|---:|---:|---:|---:|---:|")
    else:
        L.append("| 标的 | 持仓数量 | 最新价 | 市值 | 权重 |")
        L.append("|---|---:|---:|---:|---:|")
    for h in p["holdings"]:
        if has_cost:
            pnl = "—" if h["pnl"] is None else money(h["pnl"])
            pct = "—" if h["pnl_pct"] is None else f"{h['pnl_pct']:+.2%}"
            cost = "—" if h["cost"] is None else f"${h['cost']:,.2f}"
            L.append(f"| {h['ticker']} | {h['shares']:,.4g} | ${h['price']:,.2f} | ${h['market_value']:,.2f} | {h['weight']:.2%} | {cost} | {pnl} | {pct} |")
        else:
            L.append(f"| {h['ticker']} | {h['shares']:,.4g} | ${h['price']:,.2f} | ${h['market_value']:,.2f} | {h['weight']:.2%} |")
    L.append("")
    L.append("```text")
    top_w = max(h["weight"] for h in p["holdings"])
    for h in p["holdings"]:
        L.append(f"{h['ticker']:<6} {_bar(h['weight'], top_w)} {h['weight']:.2%}")
    L.append("```")
    L.append("")

    L.append("## 二、收益与风险")
    L.append("")
    L.append("| 指标 | 数值 |")
    L.append("|---|---:|")
    rows = [
        ("样本长度（年）", f"{m['years']:.2f}"),
        ("累计收益", f"{m['total_return']:+.2%}"),
        ("年化收益 CAGR", f"{m['cagr']:+.2%}"),
        ("年化波动率", f"{m['volatility']:.2%}"),
        ("夏普比率", f"{m['sharpe']:.2f}"),
        ("索提诺比率", f"{m['sortino']:.2f}"),
        ("最大回撤", f"{m['max_drawdown']:.2%}"),
        ("卡玛比率", f"{m['calmar']:.2f}"),
        ("上涨交易日占比", f"{m['hit_rate']:.2%}"),
        ("最佳单日", f"{m['best_day']:+.2%}"),
        ("最差单日", f"{m['worst_day']:+.2%}"),
    ]
    for k, v in rows:
        L.append(f"| {k} | {v} |")
    L.append("")

    L.append("## 三、风险贡献（谁在真正承担波动）")
    L.append("")
    L.append("| 标的 | 权重 | 年化边际波动 | 年化风险贡献 | 风险占比 |")
    L.append("|---|---:|---:|---:|---:|")
    for r in p["risk_contributions"]:
        L.append(f"| {r['ticker']} | {r['weight']:.2%} | {r['marginal_vol']:.2%} | {r['risk_contribution']:.2%} | {r['risk_pct']:.2%} |")
    L.append(f"| **合计** | **100.00%** | | **{p['annual_volatility']:.2%}** | **100.00%** |")
    L.append("")
    L.append("> 单只标的的风险占比 = 它对组合方差的贡献 / 组合总方差。风险占比显著高于权重，说明它在放大组合波动；显著更低则说明它在分散风险。")
    L.append("")

    L.append("## 四、回撤画像")
    L.append("")
    L.append(f"- 最大回撤：**{dd['max_drawdown']:.2%}**")
    L.append(f"- 前高日：{dd['peak_date']} → 谷底日：{dd['trough_date']}（下跌用时 {dd['decline_sessions']} 个交易日）")
    if dd["recovered"]:
        L.append(f"- 修复日：{dd['recovery_date']}（谷底到新高 {dd['recovery_sessions']} 个交易日）")
    else:
        L.append(f"- 截至样本末仍在水下 {dd['underwater_sessions']} 个交易日")
    L.append(f"- 样本末回撤：{dd['current_drawdown']:.2%}")
    L.append("")

    L.append("## 五、集中度")
    L.append("")
    L.append(f"- 赫芬达尔指数 HHI：{conc['hhi']:.4f}（Σwᵢ²）")
    L.append(f"- 等效持仓数：{conc['effective_holdings']:.2f} 只（1 / HHI）")
    L.append(f"- 第一大持仓权重：{conc['top_weight']:.2%}；前三大合计：{conc['top3_weight']:.2%}")
    L.append("")

    L.append("## 六、再平衡清单")
    L.append("")
    if p["target"] is None:
        L.append("本次没有可用的目标组合，未生成调仓清单。")
    else:
        t = p["target"]
        label = "最大夏普组合（样本估计）" if t["method"] == "max-sharpe" else "等权组合"
        L.append(f"目标：**{label}**" + (f"，预期年化收益 {t['expected_return']:.2%}、波动 {t['volatility']:.2%}、夏普 {t['sharpe']:.2f}" if t["method"] == "max-sharpe" else ""))
        L.append("")
        L.append("| 标的 | 现权重 | 目标权重 | 操作 | 股数 | 金额 |")
        L.append("|---|---:|---:|---|---:|---:|")
        action_cn = {"buy": "买入", "sell": "卖出", "hold": "不动"}
        for o in p["orders"]:
            L.append(f"| {o['ticker']} | {o['current_weight']:.2%} | {o['target_weight']:.2%} | {action_cn.get(o['action'], o['action'])} | {o['shares']:+.3f} | {money(o['value'])} |")
        L.append("")
        L.append(f"双边换手率（Σ|Δw|）：**{p['turnover']:.2%}**；总市值 ${p['value']:,.2f}（按最新收盘价估算，未计手续费、税费与滑点）。")
    L.append("")

    L.append("## 七、体检结论")
    L.append("")
    for v in p["verdicts"]:
        L.append(f"- {v}")
    L.append("")
    L.append("---")
    L.append("")
    L.append("由 miniport 生成 · 历史数据只能描述过去，所有数字都可以用同一份 CSV 复现。")
    L.append("")
    return "\n".join(L)


def write_text(path: str, text: str) -> None:
    from pathlib import Path

    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")
