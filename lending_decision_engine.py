"""
lending_decision_engine.py
==========================
Collateral Intelligence + Lending Decision Layer

Wraps the existing valuation engine with:
  1. lending_decision_engine()   — risk tier, LTV cap, lendability flag
  2. generate_decision_summary() — four human-readable executive fields
  3. generate_one_line_insight() — single judge-facing sentence
  4. evaluate_property_full()    — master integration function

Rule: zero modifications to valuation_engine.py core logic.
All financial decisions are deterministic and fully auditable.
"""

import json
from typing import Dict, Any, List

from valuation_engine import evaluate_property, ValuationError, _fmt


# ─────────────────────────────────────────────────────────────────
# FUNCTION 1: LENDING DECISION ENGINE
# ─────────────────────────────────────────────────────────────────

def lending_decision_engine(
    liquidity_score: int,
    legal_score: float,
    confidence_score: float,
) -> Dict[str, Any]:
    """
    Derives a lending recommendation from three key collateral risk signals.

    Decision Matrix (base tier before adjustments):
    ┌──────────────────────────────┬──────────┬──────────┐
    │ Liquidity Score              │ Risk     │ Base LTV │
    ├──────────────────────────────┼──────────┼──────────┤
    │ ≥ 80  (High)                 │ Low      │  75%     │
    │ 60–79 (Moderate)             │ Medium   │  65%     │
    │ 40–59 (Low)                  │ High     │  55%     │
    │ < 40  (Illiquid)             │ High     │  45%     │
    └──────────────────────────────┴──────────┴──────────┘

    Sequential adjustments applied AFTER base:
    ┌────────────────────────────────────┬───────────────────────────────────┐
    │ Condition                          │ Effect                            │
    ├────────────────────────────────────┼───────────────────────────────────┤
    │ legal_score < 40                   │ Escalate risk tier, −5% LTV       │
    │ legal_score 40–59                  │ −2.5% LTV                         │
    │ confidence_score < 0.40            │ Escalate to High, −15% LTV        │
    │ confidence_score 0.40–0.59         │ Escalate one tier, −10% LTV       │
    │ confidence_score 0.60–0.79         │ −5% LTV                           │
    └────────────────────────────────────┴───────────────────────────────────┘

    Lendable = False ONLY when:
    - confidence_score < 0.40 (data too sparse for any reliable decision), OR
    - liquidity_score < 40 AND legal_score < 40 (dual distress — hostile recovery)

    LTV is rounded to nearest 5% and floored at 30%.
    """
    reasons = []

    # --- Step 1: Base risk and LTV from liquidity ---
    if liquidity_score >= 80:
        base_risk = "low"
        base_ltv  = 0.75
        reasons.append(f"High liquidity (score={liquidity_score}) set base risk tier to LOW with 75% LTV.")
    elif liquidity_score >= 60:
        base_risk = "medium"
        base_ltv  = 0.65
        reasons.append(f"Moderate liquidity (score={liquidity_score}) set base risk tier to MEDIUM with 65% LTV.")
    elif liquidity_score >= 40:
        base_risk = "high"
        base_ltv  = 0.55
        reasons.append(f"Low liquidity (score={liquidity_score}) set base risk tier to HIGH with 55% LTV.")
    else:
        base_risk = "high"
        base_ltv  = 0.45
        reasons.append(f"Illiquid asset (score={liquidity_score}) set base risk tier to HIGH with 45% LTV.")

    # --- Step 2: Legal score adjustment ---
    if legal_score < 40:
        base_ltv -= 0.05
        reasons.append(
            f"Poor legal clarity (score={int(legal_score)}) escalated risk tier and reduced LTV by 5% "
            f"— title disputes and SARFAESI recovery costs are material."
        )
        if base_risk == "low":
            base_risk = "medium"
        elif base_risk == "medium":
            base_risk = "high"
    elif legal_score < 60:
        base_ltv -= 0.025
        reasons.append(
            f"Moderate legal standing (score={int(legal_score)}) reduced LTV by 2.5% "
            f"— some title friction expected in enforcement."
        )

    # --- Step 3: Confidence score adjustment ---
    if confidence_score < 0.40:
        base_ltv -= 0.15
        base_risk = "high"
        reasons.append(
            f"Very low model confidence ({confidence_score:.2f}) — insufficient input data. "
            f"LTV reduced by 15%; manual valuation review mandatory before disbursement."
        )
    elif confidence_score < 0.60:
        base_ltv -= 0.10
        reasons.append(
            f"Low model confidence ({confidence_score:.2f}) reduced LTV by 10% and escalated risk tier. "
            f"Recommend on-site verification before credit sanction."
        )
        if base_risk == "low":
            base_risk = "medium"
        elif base_risk == "medium":
            base_risk = "high"
    elif confidence_score < 0.80:
        base_ltv -= 0.05
        reasons.append(
            f"Moderate model confidence ({confidence_score:.2f}) applied a precautionary 5% LTV reduction."
        )

    # --- Floor LTV ---
    base_ltv = max(0.30, base_ltv)

    # --- Lendability ---
    dual_distress = (liquidity_score < 40) and (legal_score < 40)
    lendable = (confidence_score >= 0.40) and not dual_distress

    if not lendable:
        if confidence_score < 0.40:
            reasons.append("LENDABLE: NO — confidence too low for any reliable credit decision.")
        else:
            reasons.append("LENDABLE: NO — simultaneous illiquidity and legal distress exceeds acceptable risk threshold.")
    else:
        reasons.append(
            "LENDABLE: YES — subject to standard due diligence, LTV covenant, and legal title verification."
        )

    # --- Round to nearest 5% ---
    ltv_rounded = round(base_ltv * 20) / 20
    ltv_str     = f"{int(ltv_rounded * 100)}%"

    # --- Risk color ---
    risk_color = {"low": "GREEN", "medium": "YELLOW", "high": "RED"}[base_risk]

    return {
        "lendable":       lendable,
        "risk_level":     base_risk,
        "risk_color":     risk_color,
        "ltv_suggestion": ltv_str,
        "reasoning":      " | ".join(reasons),
    }


# ─────────────────────────────────────────────────────────────────
# FUNCTION 2: DECISION SUMMARY
# ─────────────────────────────────────────────────────────────────

def generate_decision_summary(
    market_value_range:   List[float],
    distress_value_range: List[float],
    liquidity_score:      int,
    liquidity_category:   str,
    legal_score:          float,
    time_to_sell_days:    List[int],
    risk_level:           str,
    ltv_suggestion:       str,
    model_components:     Dict[str, Any],
) -> Dict[str, str]:
    """
    Produces four executive-level summary strings, each answering a core
    credit underwriting question readable by a non-technical judge or committee.

    Q1: What is this property worth, and on what basis?
    Q2: How liquid is the exit, and how long will it take?
    Q3: How much can we recover in a forced-sale scenario?
    Q4: What is the bottom-line risk and our LTV stance?
    """
    mid_market    = (market_value_range[0]   + market_value_range[1])   / 2
    mid_distress  = (distress_value_range[0] + distress_value_range[1]) / 2
    recovery_pct  = round(mid_distress / mid_market * 100, 1)
    premium_pct   = model_components.get("market_premium_percent", 0)
    dep_pct       = model_components.get("depreciation_percent", 0)
    land_val      = model_components.get("land_value", 0)
    t2s_min, t2s_max = time_to_sell_days

    # Q1: Valuation basis
    valuation_basis = (
        f"Property valued at {_fmt(mid_market)} — {premium_pct:.1f}% above government circle rate, "
        f"reflecting actual transaction demand over regulatory floor pricing. "
        f"Structural depreciation of {dep_pct:.1f}% applied to the building component only; "
        f"land value of {_fmt(land_val)} (40% of base) is fully preserved and unaffected by asset age."
    )

    # Q2: Liquidity status
    liq_descriptions = {
        "High":     ("strong buyer demand and minimal exit friction", "fast"),
        "Moderate": ("adequate buyer interest with moderate marketing timeline", "manageable"),
        "Low":      ("thin buyer pool requiring extended active marketing", "protracted"),
        "Illiquid": ("very limited market demand; only opportunistic buyers expected", "severely extended"),
    }
    liq_desc, pace = liq_descriptions.get(liquidity_category, ("undetermined", "uncertain"))
    liquidity_status = (
        f"{liquidity_category} liquidity (score {liquidity_score}/100) — {liq_desc}. "
        f"Estimated time to exit: {t2s_min}–{t2s_max} days ({pace} disposal pace)."
    )

    # Q3: Recovery outlook
    if legal_score >= 75:
        legal_context = "Clean title and strong legal standing support smooth SARFAESI enforcement."
    elif legal_score >= 50:
        legal_context = "Standard legal position — moderate enforcement friction expected under SARFAESI."
    else:
        legal_context = "Significant legal/title complexity; enforcement likely contested and slow."

    recovery_outlook = (
        f"Distress recovery estimated at {_fmt(mid_distress)} ({recovery_pct}% of market value). "
        f"{legal_context}"
    )

    # Q4: Overall risk
    risk_labels = {
        "low":    "LOW — collateral is well-supported; lender exposure is adequately protected.",
        "medium": "MEDIUM — acceptable with standard LTV haircut and ongoing covenant monitoring.",
        "high":   "HIGH — requires conservative LTV, additional credit enhancement, or co-collateral.",
    }
    overall_risk = (
        f"Overall credit risk classification: {risk_labels[risk_level]} "
        f"Recommended maximum LTV: {ltv_suggestion}."
    )

    return {
        "valuation_basis":  valuation_basis,
        "liquidity_status": liquidity_status,
        "recovery_outlook": recovery_outlook,
        "overall_risk":     overall_risk,
    }


# ─────────────────────────────────────────────────────────────────
# FUNCTION 3: ONE-LINE INSIGHT
# ─────────────────────────────────────────────────────────────────

def generate_one_line_insight(
    liquidity_category: str,
    risk_level:         str,
    lendable:           bool,
    ltv_suggestion:     str,
    market_value_range: List[float],
    time_to_sell_days:  List[int],
    legal_score:        float,
) -> str:
    """
    Single, high-impact sentence capturing the full collateral risk picture.
    Designed to be the first thing a judge reads — conveys value, risk, and
    recommendation in one scan.
    """
    mid_market = (market_value_range[0] + market_value_range[1]) / 2
    t2s_max    = time_to_sell_days[1]

    legal_tag = (
        "legally clear"              if legal_score >= 75
        else "with legal complexities" if legal_score < 50
        else "with adequate legal standing"
    )

    if not lendable:
        return (
            f"Illiquid, {legal_tag} asset valued at {_fmt(mid_market)} with a {t2s_max}-day exit horizon — "
            f"NOT recommended as standalone collateral; supplementary guarantees or co-collateral required."
        )
    elif risk_level == "low":
        return (
            f"{liquidity_category}-liquidity, {legal_tag} asset valued at {_fmt(mid_market)} — "
            f"LOW-risk collateral with a sub-{t2s_max}-day exit window; LTV up to {ltv_suggestion} recommended."
        )
    elif risk_level == "medium":
        return (
            f"{liquidity_category}-liquidity, {legal_tag} asset at {_fmt(mid_market)} with a {t2s_max}-day exit — "
            f"MEDIUM-risk collateral; LTV capped at {ltv_suggestion} with standard covenant monitoring."
        )
    else:
        return (
            f"High-risk, {liquidity_category.lower()}-liquidity, {legal_tag} asset at {_fmt(mid_market)} "
            f"({t2s_max}-day exit horizon) — lendable only at conservative {ltv_suggestion} LTV "
            f"with enhanced credit protection in place."
        )


# ─────────────────────────────────────────────────────────────────
# FUNCTION 4: MASTER INTEGRATION PIPELINE
# ─────────────────────────────────────────────────────────────────

def evaluate_property_full(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Collateral Intelligence + Lending Decision System — complete pipeline.

    Execution sequence:
      Step 1: Core valuation engine   → market value, distress, liquidity, confidence
      Step 2: Lending decision        → risk tier, LTV cap, lendability
      Step 3: Decision summary        → four executive-readable fields
      Step 4: One-line insight        → single judge-facing statement
      Step 5: Assemble complete output package

    Input schema: same as evaluate_property() in valuation_engine.py
    Output: superset — all valuation fields + decision fields.
    """

    # Step 1: Core engine (all financial logic lives here)
    valuation = evaluate_property(input_data)

    # Resolve effective legal_score used by the engine (mirrors safe fallback)
    legal_score = input_data.get("legal_score")
    if legal_score is None:
        legal_score = 50.0

    # Step 2: Lending decision
    decision = lending_decision_engine(
        liquidity_score  = valuation["liquidity_score"],
        legal_score      = legal_score,
        confidence_score = valuation["confidence_score"],
    )

    # Step 3: Decision summary
    summary = generate_decision_summary(
        market_value_range   = valuation["market_value_range"],
        distress_value_range = valuation["distress_value_range"],
        liquidity_score      = valuation["liquidity_score"],
        liquidity_category   = valuation["liquidity_category"],
        legal_score          = legal_score,
        time_to_sell_days    = valuation["time_to_sell_days"],
        risk_level           = decision["risk_level"],
        ltv_suggestion       = decision["ltv_suggestion"],
        model_components     = valuation["model_components"],
    )

    # Step 4: One-line insight
    insight = generate_one_line_insight(
        liquidity_category  = valuation["liquidity_category"],
        risk_level          = decision["risk_level"],
        lendable            = decision["lendable"],
        ltv_suggestion      = decision["ltv_suggestion"],
        market_value_range  = valuation["market_value_range"],
        time_to_sell_days   = valuation["time_to_sell_days"],
        legal_score         = legal_score,
    )

    # Step 5: Assemble
    return {
        # ── Core valuation (unchanged from engine) ──────────────
        "market_value_range":   valuation["market_value_range"],
        "distress_value_range": valuation["distress_value_range"],
        "liquidity_score":      valuation["liquidity_score"],
        "liquidity_category":   valuation["liquidity_category"],
        "time_to_sell_days":    valuation["time_to_sell_days"],
        "confidence_score":     valuation["confidence_score"],
        "key_drivers":          valuation["key_drivers"],
        "model_components":     valuation["model_components"],

        # ── Decision intelligence (new) ─────────────────────────
        "lending_recommendation": decision,
        "decision_summary":       summary,
        "one_line_insight":       insight,
    }


# ─────────────────────────────────────────────────────────────────
# DEMO — THREE SCENARIOS
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":

    _SCENARIOS = [
        {
            "label": "SCENARIO A — Premium Urban Asset (Low Risk)",
            "input": {
                "location_score": 88, "property_score": 82,
                "market_score":   75, "legal_score":    92,
                "size": 2000, "age": 5, "circle_rate": 10000,
            },
        },
        {
            "label": "SCENARIO B — Moderate Suburban Asset (Medium Risk)",
            "input": {
                "location_score": 62, "property_score": 60,
                "market_score":   55, "legal_score":    70,
                "size": 1200, "age": 14, "circle_rate": 6000,
            },
        },
        {
            "label": "SCENARIO C — Distressed Rural Asset (High Risk / Not Lendable)",
            "input": {
                "location_score": 28, "property_score": 35,
                "market_score":   20, "legal_score":    32,
                "size": 900, "age": 28, "circle_rate": 2000,
            },
        },
    ]

    for scenario in _SCENARIOS:
        print("\n" + "=" * 66)
        print(f"  {scenario['label']}")
        print("=" * 66)

        result = evaluate_property_full(scenario["input"])
        rec    = result["lending_recommendation"]
        ds     = result["decision_summary"]

        print(f"\n  [INSIGHT] {result['one_line_insight']}\n")

        print("  LENDING RECOMMENDATION:")
        print(f"    Lendable   : {'YES' if rec['lendable'] else 'NO'}")
        print(f"    Risk Level : {rec['risk_level'].upper()} [{rec['risk_color']}]")
        print(f"    LTV Cap    : {rec['ltv_suggestion']}")
        print(f"    Reasoning  :")
        for part in rec["reasoning"].split(" | "):
            print(f"      - {part}")

        print("\n  DECISION SUMMARY:")
        print(f"    Valuation  : {ds['valuation_basis']}")
        print(f"    Liquidity  : {ds['liquidity_status']}")
        print(f"    Recovery   : {ds['recovery_outlook']}")
        print(f"    Risk       : {ds['overall_risk']}")

        print("\n  VALUATION:")
        mv  = result["market_value_range"]
        dv  = result["distress_value_range"]
        print(f"    Market     : {_fmt(mv[0])} – {_fmt(mv[1])}")
        print(f"    Distress   : {_fmt(dv[0])} – {_fmt(dv[1])}")
        print(f"    Confidence : {result['confidence_score']:.0%}")
        print(f"    Liquidity  : {result['liquidity_score']}/100 ({result['liquidity_category']})")
        print(f"    Time Exit  : {result['time_to_sell_days'][0]}–{result['time_to_sell_days'][1]} days")
