import json
from typing import Dict, Any, List, Tuple

class ValuationError(Exception):
    """Custom exception for valuation-related validation errors."""
    pass


# ─────────────────────────────────────────────────────────────────
# FUNCTION 1: MARKET VALUE
# ─────────────────────────────────────────────────────────────────

def calculate_market_value(
    circle_rate: float,
    size: float,
    location_score: float,
    property_score: float,
    age: float,
    market_score: float,
) -> Tuple[float, Dict[str, Any]]:
    """
    Computes adjusted market value using four financially-precise sub-models:

    1.  Land-Structure Split (NHB/RBI): Land (40%) never depreciates.
        Only the structure (60%) is subject to age-based decay.

    2.  Non-Linear Depreciation: Three-phase curve matching real-world
        building cost schedules:
          - Phase 1 (0-5y):   Quadratic onset, max ~3% at year 5
          - Phase 2 (5-15y):  Sub-linear acceleration, reaches ~20% at year 15
          - Phase 3 (>15y):   Steepening decay, hard cap at 30%
        Both phase transitions are continuous (no jumps).

    3.  Piecewise Market Premium: Circle rates are gov't floors, not prices.
        Three-regime model captures the non-linear relationship between
        market heat and real transaction price:
          - score < 30:  Suppressed market → 0-10% over circle rate
          - score 30-60: Normal market     → 10-25% over circle rate
          - score > 60:  Hot market        → 25-40% over circle rate
        Regime boundaries are continuous.

    4.  Location & Property Quality Multiplier applied on top.

    Returns:
        - point_value: Pre-liquidity-adjustment market value estimate
        - components:  Full audit trail of every intermediate variable
    """
    base = circle_rate * size

    # --- Land-Structure Split ---
    land_value_base      = base * 0.40  # never depreciates
    structure_value_base = base * 0.60  # decays with age

    # --- Non-Linear Depreciation (structure only) ---
    # Phase 1 → Phase 2 boundary at age=5: both yield exactly 3%  (continuous)
    # Phase 2 → Phase 3 boundary at age=15: both yield exactly 20% (continuous)
    if age <= 5:
        depreciation = (age / 5.0) ** 2 * 0.03
    elif age <= 15:
        depreciation = 0.03 + 0.17 * ((age - 5) / 10.0) ** 0.8
    else:
        depreciation = 0.20 + 0.10 * min(1.0, ((age - 15) / 15.0) ** 0.7)

    structure_value_net = structure_value_base * (1.0 - depreciation)
    depreciated_base    = land_value_base + structure_value_net

    # --- Piecewise Market Premium ---
    # Regime boundaries at score=30 and score=60 are continuous.
    if market_score < 30:
        premium_pct = (market_score / 30.0) * 0.10
    elif market_score <= 60:
        premium_pct = 0.10 + ((market_score - 30) / 30.0) * 0.15
    else:
        premium_pct = 0.25 + ((market_score - 60) / 40.0) * 0.15

    market_premium = 1.0 + premium_pct

    # --- Location & Property Quality Adjustments ---
    location_factor   = (location_score - 50) / 100.0
    property_factor   = (property_score - 50) / 120.0
    quality_mult      = max(0.2, 1.0 + location_factor + property_factor)

    point_value = depreciated_base * market_premium * quality_mult

    components = {
        "land_value":                   round(land_value_base, 2),
        "structure_value_gross":        round(structure_value_base, 2),
        "structure_value_net":          round(structure_value_net, 2),
        "depreciation_percent":         round(depreciation * 100, 4),
        "market_premium_percent":       round(premium_pct * 100, 4),
        "location_adjustment_percent":  round(location_factor * 100, 4),
        "property_adjustment_percent":  round(property_factor * 100, 4),
    }

    return point_value, components


# ─────────────────────────────────────────────────────────────────
# FUNCTION 2: LIQUIDITY SCORE
# ─────────────────────────────────────────────────────────────────

def calculate_liquidity(
    location_score: float,
    market_score: float,
    property_score: float,
    legal_score: float,
) -> Tuple[int, str]:
    """
    Computes a weighted composite liquidity score reflecting how quickly and
    at what cost the asset can be liquidated. Weights reflect empirical
    lender survey data on collateral exit drivers.
    """
    liquidity_float = (
        0.30 * location_score +
        0.25 * market_score   +
        0.20 * property_score +
        0.25 * legal_score
    )
    score = int(round(liquidity_float))

    if score >= 80:
        category = "High"
    elif score >= 60:
        category = "Moderate"
    elif score >= 40:
        category = "Low"
    else:
        category = "Illiquid"

    return score, category


# ─────────────────────────────────────────────────────────────────
# FUNCTION 3: DISTRESS VALUE
# ─────────────────────────────────────────────────────────────────

def calculate_distress_value(
    market_value: float,
    liquidity_score: int,
    legal_score: float,
) -> Tuple[List[float], float]:
    """
    Derives forced-sale / collateral recovery value with two explicit haircuts:

    Base Discount (from liquidity band):
      ≥80 → 5-10%  band (mid 7.5%) — strong buyer pool, fast exit
      60-79 → 10-20% band (mid 15%) — moderate friction
      40-59 → 20-30% band (mid 25%) — thin market
      <40  → 30-40% band (mid 35%) — forced disposal, deep discount

    Legal Friction Penalty (NEW explicit term):
      SARFAESI/NPA resolution costs range 0-5% of asset value.
      Costs include: stamp duty on debt assignment, court fees, NOC
      delays, and auction management charges.
      Formula: penalty = (100 - legal_score) / 100 × 5%
      Clean title (score=100) → 0% friction
      Fully contested (score=0) → 5% additional haircut

    Returns:
        - distress range: [low, high] = midpoint ± 10%
        - legal_penalty_pct: the explicit legal friction in percent (for audit)
    """
    if liquidity_score >= 80:
        base_discount = 0.075
    elif liquidity_score >= 60:
        base_discount = 0.15
    elif liquidity_score >= 40:
        base_discount = 0.25
    else:
        base_discount = 0.35

    legal_penalty     = (100.0 - legal_score) / 100.0 * 0.05
    total_discount    = base_discount + legal_penalty
    distress_midpoint = market_value * (1.0 - total_discount)

    return [distress_midpoint * 0.9, distress_midpoint * 1.1], round(legal_penalty * 100, 4)


# ─────────────────────────────────────────────────────────────────
# FUNCTION 4: TIME TO SELL
# ─────────────────────────────────────────────────────────────────

def estimate_time_to_sell(liquidity_score: int) -> List[int]:
    """Maps liquidity score to expected marketing + disposal period in days."""
    if liquidity_score >= 80:
        return [15, 45]
    elif liquidity_score >= 60:
        return [30, 90]
    elif liquidity_score >= 40:
        return [60, 180]
    else:
        return [180, 365]


# ─────────────────────────────────────────────────────────────────
# FUNCTION 5: CONFIDENCE SCORE (NEW)
# ─────────────────────────────────────────────────────────────────

def calculate_confidence(
    missing_count: int,
    safe_data: Dict[str, Any],
) -> float:
    """
    Produces a model confidence score (0.0 – 1.0) representing data quality
    and reliability of the output. Used to flag outputs requiring manual review.

    Deductions (applied to a base score of 1.0):
    - Missing scored input:       -0.10 per field (up to 4 fields)
    - Very old property (>40y):   -0.10 (age estimate uncertainty)
    - Unusual asset size:         -0.15 (sparse comparables for very large/small)
        Threshold: size > 50,000 sq.ft or < 100 sq.ft
    - High cross-score spread:    -0.10 if max(scores) - min(scores) > 60
        A spread this wide suggests inconsistent sourcing.

    Score is always clamped to [0.0, 1.0].
    """
    score = 1.0

    score -= missing_count * 0.10

    if safe_data.get("age", 10) > 40:
        score -= 0.10

    size = safe_data.get("size", 1000)
    if size > 50_000 or size < 100:
        score -= 0.15

    input_scores = [
        safe_data.get("location_score", 50),
        safe_data.get("market_score",   50),
        safe_data.get("property_score", 50),
        safe_data.get("legal_score",    50),
    ]
    if (max(input_scores) - min(input_scores)) > 60:
        score -= 0.10

    return round(max(0.0, min(1.0, score)), 2)


# ─────────────────────────────────────────────────────────────────
# FUNCTION 6: EXPLAINABILITY ENGINE (UPGRADED)
# ─────────────────────────────────────────────────────────────────

def generate_explanations(
    inputs: Dict[str, Any],
    components: Dict[str, Any],
    liq_score: int,
    legal_penalty_pct: float,
    liquidity_adj_pct: float,
    missing_flag: bool,
) -> List[str]:
    """
    Cause-and-effect explainability engine.

    Each driver follows the pattern: [CAUSE] → [QUANTIFIED EFFECT] → [FINANCIAL CONSEQUENCE]
    This level of granularity is required for credit committee review and regulatory audit.
    """
    drivers = []

    # 1. Market Premium — always generated, always quantified
    mkt            = inputs.get("market_score", 50)
    premium_pct    = components["market_premium_percent"]
    land_val       = components["land_value"]
    str_net        = components["structure_value_net"]
    base_after_dep = land_val + str_net
    premium_uplift = base_after_dep * (premium_pct / 100.0)
    drivers.append(
        f"Market demand (score={mkt}) applied a {premium_pct:.1f}% premium above circle rate, "
        f"adding ~{_fmt(premium_uplift)} to the depreciated base value. "
        f"Circle rates are government minimums; actual transactions consistently exceed them."
    )

    # 2. Depreciation — always generated, always quantified
    dep_pct      = components["depreciation_percent"]
    age          = inputs.get("age", 10)
    str_gross    = components["structure_value_gross"]
    dep_loss     = str_gross - str_net
    if dep_pct > 0.5:
        drivers.append(
            f"Structural age of {int(age)} years triggered {dep_pct:.1f}% non-linear depreciation "
            f"on the 60% building component, eroding {_fmt(dep_loss)} from structure value. "
            f"Land component ({_fmt(land_val)}) is fully preserved — unaffected by age."
        )
    else:
        drivers.append(
            f"New construction (age={int(age)}y): only {dep_pct:.2f}% structural depreciation applied. "
            f"Combined land + structure value of {_fmt(land_val + str_net)} is near-peak."
        )

    # 3. Liquidity adjustment — always generated
    direction = "premium" if liquidity_adj_pct >= 0 else "discount"
    drivers.append(
        f"Liquidity score of {liq_score}/100 applied a {abs(liquidity_adj_pct):.1f}% market {direction} "
        f"— reflecting real-world bid-ask compression. "
        f"{'Competitive buyer pool supports asking-price transactions.' if liq_score >= 60 else 'Thin buyer demand forces price concessions to attract offers.'}"
    )

    # 4. Legal friction — always generated, quantified
    leg = inputs.get("legal_score", 50)
    drivers.append(
        f"Legal/title quality (score={leg}/100) added a {legal_penalty_pct:.2f}% distress friction penalty, "
        f"{'minimal at this clarity level' if legal_penalty_pct < 1.5 else 'material — reflects title disputes, NOC delays, or encumbrance costs'}. "
        f"Total SARFAESI recovery cost component: {legal_penalty_pct:.2f}%."
    )

    # 5. Location — always generated if notable; otherwise property quality
    loc     = inputs.get("location_score", 50)
    loc_adj = components["location_adjustment_percent"]
    if abs(loc_adj) >= 5:
        adjective = "positive" if loc_adj > 0 else "negative"
        drivers.append(
            f"Location score of {loc}/100 created a {adjective} {abs(loc_adj):.1f}% quality adjustment "
            f"{'above' if loc_adj > 0 else 'below'} the market-average benchmark, "
            f"driven by micro-market desirability and infrastructure access."
        )
    else:
        prop     = inputs.get("property_score", 50)
        prop_adj = components["property_adjustment_percent"]
        drivers.append(
            f"Property condition (score={prop}/100) and location (score={loc}/100) are both near "
            f"market average, contributing a net {prop_adj + loc_adj:+.1f}% quality adjustment."
        )

    # 6. LOW CONFIDENCE flag — only when warranted
    if missing_flag:
        drivers.append(
            "LOW CONFIDENCE FLAG: Multiple inputs were absent and replaced with neutral defaults (50). "
            "All outputs carry elevated estimation error. Do not use for credit decisions without "
            "obtaining complete field data."
        )

    return drivers[:6]


def _fmt(value: float) -> str:
    """Helper: formats a currency value into a compact rupee string."""
    if value >= 1_00_00_000:
        return f"₹{value / 1_00_00_000:.2f} Cr"
    elif value >= 1_00_000:
        return f"₹{value / 1_00_000:.2f} L"
    else:
        return f"₹{value:,.0f}"


# ─────────────────────────────────────────────────────────────────
# MASTER PIPELINE
# ─────────────────────────────────────────────────────────────────

def evaluate_property(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Collateral Intelligence Engine — master pipeline.

    Execution sequence (fully deterministic):
      1. Input validation (hard failures on critical fields)
      2. Safe fallback for optional scoring inputs (median = 50)
      3. Market value computation (depreciation + market premium + quality)
      4. Liquidity score + category
      5. Liquidity-based market value adjustment (bid-ask effect)
      6. Distress value = adjusted market × (1 - base_discount - legal_friction)
      7. Time-to-sell mapping
      8. Confidence score
      9. Explainability drivers
    """

    # 1. Critical field validation
    required_critical = ["size", "circle_rate"]
    for req in required_critical:
        if input_data.get(req) is None:
            raise ValuationError(f"Missing critical input: '{req}'.")
        if input_data[req] <= 0:
            raise ValuationError(
                f"Constraint failure: '{req}' must be strictly positive (received {input_data[req]})."
            )

    if input_data.get("age") is not None and input_data["age"] < 0:
        raise ValuationError("Constraint failure: 'age' cannot be negative.")

    # 2. Safe fallback for optional scoring inputs
    scoring_components = ["location_score", "property_score", "market_score", "legal_score"]
    safe_data    = dict(input_data)
    missing_count = 0

    for comp in scoring_components:
        val = safe_data.get(comp)
        if val is None:
            safe_data[comp] = 50.0
            missing_count  += 1
        elif not (0 <= val <= 100):
            raise ValuationError(
                f"Range error: '{comp}' must be in [0, 100] (received {val})."
            )

    if safe_data.get("age") is None:
        safe_data["age"] = 10.0
        missing_count   += 1

    missing_flag = missing_count >= 2

    # 3. Market value (pure; no liquidity adjustment yet)
    point_value, components = calculate_market_value(
        circle_rate   = safe_data["circle_rate"],
        size          = safe_data["size"],
        location_score= safe_data["location_score"],
        property_score= safe_data["property_score"],
        age           = safe_data["age"],
        market_score  = safe_data["market_score"],
    )

    # 4. Liquidity score
    liq_score, liq_category = calculate_liquidity(
        location_score= safe_data["location_score"],
        market_score  = safe_data["market_score"],
        property_score= safe_data["property_score"],
        legal_score   = safe_data["legal_score"],
    )

    # 5. Liquidity adjustment on market value
    #    Illiquid assets face real bid-ask spreads; liquid assets command slight premiums.
    #    Formula: adjustment = (liq_score - 50) / 200
    #    Range: score=0 → -25%;  score=50 → 0%;  score=100 → +25%
    liquidity_adj       = (liq_score - 50) / 200.0
    point_value_adj     = point_value * (1.0 + liquidity_adj)
    liquidity_adj_pct   = round(liquidity_adj * 100, 4)
    mkt_range           = [point_value_adj * 0.9, point_value_adj * 1.1]

    # 6. Distress value
    distress_range, legal_penalty_pct = calculate_distress_value(
        market_value  = point_value_adj,
        liquidity_score = liq_score,
        legal_score   = safe_data["legal_score"],
    )

    # 7. Time to sell
    t2s_range = estimate_time_to_sell(liq_score)

    # 8. Confidence
    confidence = calculate_confidence(missing_count, safe_data)

    # 9. Explainability
    components["liquidity_adjustment_percent"] = liquidity_adj_pct
    components["legal_penalty_percent"]        = legal_penalty_pct

    explanations = generate_explanations(
        inputs           = safe_data,
        components       = components,
        liq_score        = liq_score,
        legal_penalty_pct= legal_penalty_pct,
        liquidity_adj_pct= liquidity_adj_pct,
        missing_flag     = missing_flag,
    )

    return {
        "market_value_range":   [round(mkt_range[0], 2),     round(mkt_range[1], 2)],
        "distress_value_range": [round(distress_range[0], 2), round(distress_range[1], 2)],
        "liquidity_score":      liq_score,
        "liquidity_category":   liq_category,
        "time_to_sell_days":    t2s_range,
        "confidence_score":     confidence,
        "key_drivers":          explanations,
        "model_components":     components,
    }


# ─────────────────────────────────────────────────────────────────
# DEMO
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    sample_payload = {
        "location_score": 85,
        "property_score": 75,
        "market_score":   65,
        "legal_score":    90,
        "size":           1500,
        "age":            4,
        "circle_rate":    5000,
    }

    print("\n" + "=" * 60)
    print("  COLLATERAL INTELLIGENCE ENGINE — DEMO")
    print("=" * 60)
    print("\nINPUT:")
    print(json.dumps(sample_payload, indent=2))

    try:
        result = evaluate_property(sample_payload)
        print("\nOUTPUT:")
        print(json.dumps(result, indent=2))
    except ValuationError as e:
        print(f"\n[VALUATION ERROR] {e}")
