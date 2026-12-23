"""miniport 的测试：数据层、体检计算、报告渲染和 CLI。

运行：pytest -q
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from miniport import cli  # noqa: E402
from miniport import performance as perf  # noqa: E402
from miniport import xirr as xi  # noqa: E402
from miniport.data import (  # noqa: E402
    DEMO_HOLDINGS,
    DEMO_PRICES,
    DataError,
    load_prices_csv,
    normalize,
    parse_weights,
    read_holdings,
    resolve_prices,
    value_holdings,
)
from miniport.diagnose import (  # noqa: E402
    build_checkup,
    concentration,
    drawdown_analysis,
    render_markdown,
    risk_contribution,
)


# --------------------------------------------------------------------------- data


def test_demo_prices_load():
    prices = load_prices_csv(DEMO_PRICES)
    assert list(prices.columns) == ["GOOG", "AMZN", "MCD", "DIS"]
    assert len(prices) == 754
    assert prices.index.is_monotonic_increasing
    assert (prices > 0).all().all()


def test_csv_forward_fills_and_drops_empty_rows(tmp_path):
    n = 80
    idx = pd.bdate_range("2024-01-01", periods=n)
    df = pd.DataFrame({"Date": idx.strftime("%Y-%m-%d"), "AAA": np.linspace(10, 20, n), "BBB": np.linspace(30, 40, n)})
    df.loc[10, "AAA"] = np.nan
    df.loc[20, "BBB"] = np.nan
    p = tmp_path / "prices.csv"
    df.to_csv(p, index=False)
    prices = load_prices_csv(p)
    assert prices.shape == (n, 2)
    assert not prices.isna().any().any()
    # 缺失值被前值填充，而不是被线性插值
    assert prices["AAA"].iloc[10] == prices["AAA"].iloc[9]


def test_csv_too_short_raises(tmp_path):
    p = tmp_path / "short.csv"
    pd.DataFrame({"Date": pd.bdate_range("2024-01-01", periods=10).strftime("%Y-%m-%d"), "A": range(10, 20)}).to_csv(p, index=False)
    with pytest.raises(DataError, match="至少需要"):
        load_prices_csv(p)


def test_csv_negative_price_raises(tmp_path):
    n = 70
    df = pd.DataFrame({"Date": pd.bdate_range("2024-01-01", periods=n).strftime("%Y-%m-%d"), "A": 10.0, "B": 5.0})
    df.loc[3, "B"] = -1.0
    p = tmp_path / "neg.csv"
    df.to_csv(p, index=False)
    with pytest.raises(DataError, match="正数"):
        load_prices_csv(p)


def test_resolve_prices_filters_and_reports_missing():
    prices = resolve_prices(["goog", "DIS"])
    assert list(prices.columns) == ["GOOG", "DIS"]
    with pytest.raises(DataError, match="TSLA"):
        resolve_prices(["TSLA"])


def test_read_holdings_merges_duplicates(tmp_path):
    p = tmp_path / "h.csv"
    p.write_text("ticker,shares,cost\nGOOG,10,100\nAMZN,5,\ngoog,10,200\n", encoding="utf-8")
    rows = read_holdings(p)
    by = {r["ticker"]: r for r in rows}
    assert set(by) == {"GOOG", "AMZN"}
    assert by["GOOG"]["shares"] == 20
    assert by["GOOG"]["cost"] == pytest.approx(150)
    assert by["AMZN"]["cost"] is None


def test_read_holdings_requires_columns(tmp_path):
    p = tmp_path / "bad.csv"
    p.write_text("symbol,quantity\nGOOG,1\n", encoding="utf-8")
    with pytest.raises(DataError, match="ticker"):
        read_holdings(p)


def test_value_holdings_weights_sum_to_one():
    rows = read_holdings(DEMO_HOLDINGS)
    prices = resolve_prices([r["ticker"] for r in rows])
    valued = value_holdings(rows, prices)
    assert sum(valued["weights"].values()) == pytest.approx(1.0)
    assert len(valued["details"]) == 4
    assert valued["details"][0]["ticker"] == "GOOG"
    assert all("pnl" in d for d in valued["details"])


def test_parse_weights_and_normalize():
    w = parse_weights("goog:0.4, AMZN:0.6")
    assert w == {"GOOG": 0.4, "AMZN": 0.6}
    assert parse_weights("") == {}
    assert normalize({"A": 2, "B": 6}) == {"A": 0.25, "B": 0.75}
    for bad in ("GOOG", "GOOG:x", "GOOG:-1", "GOOG:0"):
        with pytest.raises(DataError):
            parse_weights(bad)


# --------------------------------------------------------------------------- diagnose


def _demo_valued():
    rows = read_holdings(DEMO_HOLDINGS)
    prices = resolve_prices([r["ticker"] for r in rows])
    return value_holdings(rows, prices), prices


def test_risk_contribution_sums_to_portfolio_volatility():
    prices = load_prices_csv(DEMO_PRICES)
    rets = prices.pct_change().dropna()
    w = {"GOOG": 0.4, "AMZN": 0.3, "MCD": 0.2, "DIS": 0.1}
    rc = risk_contribution(w, rets.cov(ddof=0))
    port = (rets.to_numpy() @ np.array([w[c] for c in rets.columns]))
    expected_vol = port.std(ddof=0) * np.sqrt(252)
    assert rc["risk_contribution"].sum() == pytest.approx(expected_vol, rel=1e-9)
    assert rc["risk_pct"].sum() == pytest.approx(1.0)
    assert rc.attrs["annual_volatility"] == pytest.approx(expected_vol, rel=1e-9)
    # 等权时总风险贡献等于组合波动
    rc_eq = risk_contribution({"GOOG": 1, "AMZN": 1, "MCD": 1, "DIS": 1}, rets.cov(ddof=0))
    assert rc_eq["risk_pct"].sum() == pytest.approx(1.0)
    assert rc_eq["weight"].sum() == pytest.approx(1.0)


def test_risk_contribution_uncorrelated_assets_proportional_to_variance():
    cov = pd.DataFrame(np.diag([0.01, 0.04]), index=["A", "B"], columns=["A", "B"])  # 日频方差
    rc = risk_contribution({"A": 0.5, "B": 0.5}, cov)
    # 独立资产：风险占比 = w_i²σ_i² / Σ w_j²σ_j² = 0.01 / 0.05 = 20%
    assert rc.loc["A", "risk_pct"] == pytest.approx(0.2)
    assert rc.loc["B", "risk_pct"] == pytest.approx(0.8)
    assert rc.attrs["annual_volatility"] == pytest.approx(np.sqrt(0.0125 * 252))


def test_risk_contribution_rejects_empty_overlap():
    cov = pd.DataFrame(np.eye(2), index=["A", "B"], columns=["A", "B"])
    with pytest.raises(ValueError):
        risk_contribution({"C": 1.0}, cov)


def test_concentration_metrics():
    equal = concentration({"A": 0.25, "B": 0.25, "C": 0.25, "D": 0.25})
    assert equal["hhi"] == pytest.approx(0.25)
    assert equal["effective_holdings"] == pytest.approx(4.0)
    assert equal["top_weight"] == pytest.approx(0.25)
    single = concentration({"A": 1.0})
    assert single["hhi"] == pytest.approx(1.0)
    assert single["effective_holdings"] == pytest.approx(1.0)


def test_drawdown_analysis_dates_and_recovery():
    idx = pd.bdate_range("2024-01-01", periods=4)
    rets = pd.Series([0.2, -0.25, 125.0 / 90.0 - 1.0, 0.0], index=idx)
    dd = drawdown_analysis(rets)
    assert dd["max_drawdown"] == pytest.approx(-0.25)
    assert dd["peak_date"] == "2024-01-01"
    assert dd["trough_date"] == "2024-01-02"
    assert dd["recovery_date"] == "2024-01-03"
    assert dd["recovered"] is True
    assert dd["decline_sessions"] == 1
    assert dd["recovery_sessions"] == 1
    assert dd["current_drawdown"] == pytest.approx(0.0)


def test_drawdown_analysis_unrecovered():
    idx = pd.bdate_range("2024-01-01", periods=4)
    rets = pd.Series([0.1, -0.3, 0.05, 0.02], index=idx)
    dd = drawdown_analysis(rets)
    assert dd["recovered"] is False
    assert dd["recovery_date"] is None
    assert dd["underwater_sessions"] == 2
    assert dd["current_drawdown"] < 0


def test_build_checkup_payload_is_json_serialisable_and_consistent():
    valued, prices = _demo_valued()
    p = build_checkup(valued, prices, risk_free=0.02, target_method="max-sharpe")
    json.dumps(p)  # 不应抛错
    assert p["value"] == pytest.approx(29763.91, abs=0.01)
    # 权重在 payload 里保留 6 位小数，合计误差不超过舍入误差
    assert sum(p["weights"].values()) == pytest.approx(1.0, abs=1e-5)
    # 体检里的波动率、风险贡献合计、绩效指标三者一致
    m = p["metrics"]
    assert m["volatility"] == pytest.approx(p["annual_volatility"], abs=1e-6)
    assert sum(r["risk_contribution"] for r in p["risk_contributions"]) == pytest.approx(m["volatility"], abs=1e-3)
    assert sum(r["risk_pct"] for r in p["risk_contributions"]) == pytest.approx(1.0, abs=1e-3)
    # 目标权重是合法组合
    t = p["target"]
    assert t is not None and t["method"] == "max-sharpe"
    assert sum(t["weights"].values()) == pytest.approx(1.0, abs=1e-6)
    assert all(v >= 0 for v in t["weights"].values())
    # 再平衡清单：买卖金额加总约为 0（自融资），持有动作股数为 0
    assert sum(o["value"] for o in p["orders"]) == pytest.approx(0.0, abs=0.05)
    for o in p["orders"]:
        if o["action"] == "hold":
            assert o["shares"] == 0.0
    assert p["turnover"] == pytest.approx(sum(abs(o["delta_weight"]) for o in p["orders"]), abs=1e-3)


def test_build_checkup_without_cost_and_without_target():
    rows = [{"ticker": "GOOG", "shares": 10, "cost": None}, {"ticker": "MCD", "shares": 5, "cost": None}]
    prices = resolve_prices(["GOOG", "MCD"])
    p = build_checkup(value_holdings(rows, prices), prices, target_method="none")
    assert p["target"] is None and p["orders"] == []
    assert all(h["pnl"] is None for h in p["holdings"])
    text = render_markdown(p)
    assert "最大回撤" in text and "浮动盈亏" not in text


def test_render_markdown_contains_all_sections():
    valued, prices = _demo_valued()
    p = build_checkup(valued, prices)
    text = render_markdown(p)
    for heading in ("# 组合体检报告", "## 一、资产与权重", "## 二、收益与风险", "## 三、风险贡献", "## 四、回撤画像", "## 五、集中度", "## 六、再平衡清单", "## 七、体检结论"):
        assert heading in text
    for t in ("GOOG", "AMZN", "MCD", "DIS"):
        assert t in text
    assert "+$" in text or "-$" in text
    assert text.rstrip().endswith("复现。")


# --------------------------------------------------------------------------- upstream core


def test_rebalance_orders_flat_line_is_hold():
    rows = perf.rebalance_orders({"A": 0.5, "B": 0.5}, {"A": 0.5, "B": 0.3, "C": 0.2}, 1000.0, {"A": 10, "B": 20, "C": 5})
    by = {r["ticker"]: r for r in rows}
    assert by["A"]["action"] == "hold" and by["A"]["shares"] == 0.0
    assert by["B"]["action"] == "sell" and by["B"]["shares"] < 0
    assert by["C"]["action"] == "buy" and by["C"]["shares"] > 0
    assert sum(r["value"] for r in rows) == pytest.approx(0.0, abs=0.01)


def test_xirr_known_rate():
    # 2020 是闰年：2020-01-01 → 2021-01-01 共 366 天，XIRR 按实际天数/365 年化
    rate = xi.xirr([(date(2020, 1, 1), -1000.0), (date(2021, 1, 1), 1100.0)])
    assert rate == pytest.approx(1.10 ** (365.0 / 366.0) - 1.0, abs=1e-6)
    # 平年一年整的现金流：年化收益率就是 10%
    assert xi.xirr([(date(2021, 1, 1), -1000.0), (date(2022, 1, 1), 1100.0)]) == pytest.approx(0.10, abs=1e-6)


def test_metrics_matches_manual_cagr():
    idx = pd.bdate_range("2023-01-02", periods=252)
    rets = pd.Series(0.001, index=idx)
    m = perf.metrics(rets, risk_free=0.0)
    assert m["total_return"] == pytest.approx(1.001 ** 252 - 1, rel=1e-4)
    assert m["max_drawdown"] == pytest.approx(0.0)
    assert m["hit_rate"] == 1.0


# --------------------------------------------------------------------------- CLI


def test_cli_demo_runs(capsys):
    assert cli.main(["demo"]) == 0
    out = capsys.readouterr().out
    assert "# 组合体检报告" in out and "再平衡清单" in out


def test_cli_checkup_writes_report_and_json(tmp_path, capsys):
    report = tmp_path / "out" / "report.md"
    js = tmp_path / "out" / "payload.json"
    code = cli.main(["checkup", str(DEMO_HOLDINGS), "-o", str(report), "--json", str(js)])
    assert code == 0
    assert report.read_text(encoding="utf-8").startswith("# 组合体检报告")
    data = json.loads(js.read_text(encoding="utf-8"))
    assert data["metrics"]["sharpe"] > 0
    assert len(data["holdings"]) == 4
    assert "体检报告已写入" in capsys.readouterr().out


def test_cli_errors_return_exit_code_2(tmp_path, capsys):
    assert cli.main(["performance", "--csv", str(tmp_path / "missing.csv")]) == 2
    assert "找不到价格文件" in capsys.readouterr().err
    assert cli.main(["performance", "GOOG", "--weights", "GOOG"]) == 2
    assert "权重格式" in capsys.readouterr().err
    assert cli.main(["optimize", "GOOG"]) == 2
    assert "至少需要 2 只" in capsys.readouterr().err


def test_cli_performance_with_custom_weights(capsys):
    assert cli.main(["performance", "GOOG", "AMZN", "--weights", "GOOG:0.6,AMZN:0.4"]) == 0
    out = capsys.readouterr().out
    assert "组合绩效" in out and "夏普比率" in out and "GOOG" in out


def test_cli_optimize_modes(capsys, tmp_path):
    js = tmp_path / "opt.json"
    assert cli.main(["optimize", "--method", "target-return", "--target", "0.2", "--json", str(js)]) == 0
    out = capsys.readouterr().out
    assert "20.00%" in out
    data = json.loads(js.read_text(encoding="utf-8"))
    assert sum(data["weights"].values()) == pytest.approx(1.0, abs=1e-3)
    assert data["return"] == pytest.approx(0.20, abs=1e-3)
    assert cli.main(["optimize", "--method", "max-sharpe"]) == 0
    assert "最大夏普组合" in capsys.readouterr().out


def test_cli_other_commands(capsys, tmp_path):
    flows = tmp_path / "flows.csv"
    flows.write_text("date,amount\n2020-01-01,-1000\n2021-01-01,1100\n", encoding="utf-8")
    assert cli.main(["xirr", str(flows)]) == 0
    assert "XIRR" in capsys.readouterr().out
    assert cli.main(["rebalance", "--weights", "GOOG:0.5,AMZN:0.5", "--target", "GOOG:0.4,AMZN:0.6", "--value", "10000"]) == 0
    out = capsys.readouterr().out
    assert "再平衡清单" in out and "买入" in out and "卖出" in out
    assert cli.main(["frontier", "--points", "4"]) == 0
    assert "有效前沿" in capsys.readouterr().out
    assert cli.main(["screen", "--top", "2"]) == 0
    assert "多因子打分" in capsys.readouterr().out
    assert cli.main(["correlation"]) == 0
    assert "相关系数" in capsys.readouterr().out
    assert cli.main(["monte-carlo", "--trials", "500"]) == 0
    assert "蒙特卡洛" in capsys.readouterr().out
