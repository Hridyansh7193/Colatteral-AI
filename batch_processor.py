"""
batch_processor.py
==================
Portfolio-level batch evaluator with aggregate risk analytics.

Standalone script: no API server required.
Reads a list of assets, runs the valuation engine on each, and
produces a full risk summary report including:
  - Per-asset results
  - Portfolio exposure totals
  - Liquidity distribution
  - Weighted average LTV
  - Concentration risk flags
"""

import json
import statistics
from typing import List, Dict, Any

from valuation_engine import evaluate_property, ValuationError


# ─────────────────────────────────────────────────────────────────
# Core Batch Evaluator
# ─────────────────────────────────────────────────────────────────

def run_batch_evaluation(
    assets: List[Dict[str, Any]],
    loan_amounts: List[float] | None = None,
) -> Dict[str, Any]:
    """
    Evaluates a portfolio of assets and returns per-asset results
    alongside aggregate risk metrics.

    Args:
        assets:        List of property input dictionaries.
        loan_amounts:  Optional parallel list of outstanding loan amounts.
                       If provided, per-asset LTV and portfolio exposure are computed.

    Returns:
        Structured report dict with 'asset_results' and 'portfolio_summary'.
    """
    if loan_amounts is not None and len(loan_amounts) != len(assets):
        raise ValueError("loan_amounts length must match assets length.")

    asset_results = []
    failures = []

    market_values_mid   = []
    distress_values_mid  = []
    liquidity_scores    = []
    ltvs                = []

    for i, asset in enumerate(assets):
        asset_id = asset.get("asset_id", f"ASSET_{i+1:04d}")
        loan_amt = loan_amounts[i] if loan_amounts else None

        try:
            result = evaluate_property(asset)

            # Midpoint of market value range
            mkt_mid  = statistics.mean(result["market_value_range"])
            dist_mid = statistics.mean(result["distress_value_range"])

            ltv = None
            if loan_amt is not None and mkt_mid > 0:
                ltv = round(loan_amt / mkt_mid * 100, 2)

            asset_record = {
                "asset_id": asset_id,
                "status": "success",
                "market_value_range": result["market_value_range"],
                "market_value_mid": round(mkt_mid, 2),
                "distress_value_range": result["distress_value_range"],
                "distress_value_mid": round(dist_mid, 2),
                "liquidity_score": result["liquidity_score"],
                "liquidity_category": result["liquidity_category"],
                "time_to_sell_days": result["time_to_sell_days"],
                "key_drivers": result["key_drivers"],
            }
            if loan_amt is not None:
                asset_record["loan_amount"] = loan_amt
                asset_record["ltv_percent"] = ltv

            asset_results.append(asset_record)

            market_values_mid.append(mkt_mid)
            distress_values_mid.append(dist_mid)
            liquidity_scores.append(result["liquidity_score"])
            if ltv is not None:
                ltvs.append(ltv)

        except (ValuationError, Exception) as e:
            asset_results.append({
                "asset_id": asset_id,
                "status": "error",
                "error": str(e),
            })
            failures.append(asset_id)

    portfolio_summary = _compute_portfolio_summary(
        asset_results, market_values_mid, distress_values_mid,
        liquidity_scores, ltvs, failures
    )

    return {
        "asset_results": asset_results,
        "portfolio_summary": portfolio_summary,
    }


# ─────────────────────────────────────────────────────────────────
# Portfolio Analytics
# ─────────────────────────────────────────────────────────────────

def _compute_portfolio_summary(
    asset_results, market_values, distress_values,
    liquidity_scores, ltvs, failures
) -> Dict[str, Any]:
    """Derives aggregate risk metrics across the evaluated portfolio."""
    
    total = len(asset_results)
    success_count = total - len(failures)

    # Liquidity bucket distribution
    liq_dist = {"High": 0, "Moderate": 0, "Low": 0, "Illiquid": 0}
    for r in asset_results:
        if r["status"] == "success":
            liq_dist[r["liquidity_category"]] += 1

    summary: Dict[str, Any] = {
        "total_assets": total,
        "successful_evaluations": success_count,
        "failed_evaluations": len(failures),
        "failed_asset_ids": failures,
    }

    if market_values:
        total_market_exposure = sum(market_values)
        total_distress_exposure = sum(distress_values)
        avg_distress_discount = round(
            (1 - total_distress_exposure / total_market_exposure) * 100, 2
        )

        summary.update({
            "total_portfolio_market_value": round(total_market_exposure, 2),
            "total_portfolio_distress_value": round(total_distress_exposure, 2),
            "avg_distress_discount_pct": avg_distress_discount,
            "avg_liquidity_score": round(statistics.mean(liquidity_scores), 1),
            "median_liquidity_score": statistics.median(liquidity_scores),
            "liquidity_distribution": liq_dist,
        })

    if ltvs:
        summary.update({
            "avg_ltv_pct": round(statistics.mean(ltvs), 2),
            "max_ltv_pct": round(max(ltvs), 2),
            "min_ltv_pct": round(min(ltvs), 2),
        })

    # Concentration risk: flag if ≥30% of assets are illiquid
    illiquid_pct = (liq_dist["Illiquid"] / success_count * 100) if success_count > 0 else 0
    summary["concentration_risk_flag"] = illiquid_pct >= 30.0
    summary["illiquid_concentration_pct"] = round(illiquid_pct, 1)

    # Stress scenario: haircut on illiquid assets
    iliquid_exposure = sum(
        r["market_value_mid"] for r in asset_results
        if r["status"] == "success" and r["liquidity_category"] == "Illiquid"
    )
    summary["illiquid_asset_exposure"] = round(iliquid_exposure, 2)

    return summary


# ─────────────────────────────────────────────────────────────────
# Demo Execution
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sample_portfolio = [
        {
            "asset_id": "PROP-001",
            "location_score": 88, "property_score": 82,
            "market_score": 75, "legal_score": 95,
            "size": 2000, "age": 3, "circle_rate": 10000,
        },
        {
            "asset_id": "PROP-002",
            "location_score": 65, "property_score": 60,
            "market_score": 55, "legal_score": 72,
            "size": 1200, "age": 12, "circle_rate": 6000,
        },
        {
            "asset_id": "PROP-003",
            "location_score": 30, "property_score": 35,
            "market_score": 20, "legal_score": 25,
            "size": 900, "age": 28, "circle_rate": 3000,
        },
        {
            "asset_id": "PROP-004",
            "location_score": 75, "property_score": 78,
            "market_score": 82, "legal_score": 88,
            "size": 3500, "age": 6, "circle_rate": 12000,
        },
        {
            # Intentionally malformed to verify error isolation
            "asset_id": "PROP-005-BAD",
            "location_score": 80, "property_score": 70,
            "market_score": 60, "legal_score": 75,
            "size": -100,  # ← invalid
            "age": 5, "circle_rate": 8000,
        },
    ]

    loan_amounts = [15_000_000, 5_000_000, 1_200_000, 28_000_000, 0]

    print("\n" + "=" * 58)
    print("  COLLATERAL VALUATION ENGINE -- PORTFOLIO BATCH REPORT")
    print("=" * 58 + "\n")

    report = run_batch_evaluation(sample_portfolio, loan_amounts=loan_amounts)

    print("--- PER-ASSET RESULTS " + "-" * 36)
    for asset in report["asset_results"]:
        if asset["status"] == "success":
            print(f"\n  [{asset['asset_id']}] {asset['liquidity_category'].upper()} LIQUIDITY")
            print(f"    Market Value   : ₹{asset['market_value_mid']:>15,.0f}  ({asset['liquidity_score']}/100)")
            print(f"    Distress Value : ₹{asset['distress_value_mid']:>15,.0f}")
            print(f"    Time to Sell   : {asset['time_to_sell_days'][0]}–{asset['time_to_sell_days'][1]} days")
            if "ltv_percent" in asset:
                print(f"    LTV            : {asset['ltv_percent']}%")
            print(f"    Top Driver     : {asset['key_drivers'][0]}")
        else:
            print(f"\n  [{asset['asset_id']}] ❌ ERROR: {asset['error']}")

    print("\n--- PORTFOLIO SUMMARY " + "-" * 36)
    ps = report["portfolio_summary"]
    print(json.dumps(ps, indent=4))
