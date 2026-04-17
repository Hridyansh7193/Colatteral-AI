"""
feature_engine.py
=================
Data Intelligence Layer — Feature Engineering Engine

Converts raw property inputs into structured feature scores consumed by
the Collateral Valuation & Liquidity Engine (valuation_engine.py).

Pipeline:
  Step 1: Location Intelligence   → location_score  (0–100)
  Step 2: Property Scoring        → property_score   (0–100)
  Step 3: Market Dynamics         → market_score     (0–100)
  Step 4: Legal Proxy Score       → legal_score      (0–100)
  Step 5: Confidence Score        → confidence_score (0–1)
  Step 6: Risk Flags              → risk_flags       (list of strings)

Design principles:
  - Fully deterministic (same input → same output, always)
  - No external APIs or ML models
  - Realistic synthetic logic based on Indian real-estate heuristics
  - All scores avoid extreme 0 or 100 — clamped to realistic bands
  - Scores correlate logically (high location → high market, old → lower property)
"""

from typing import Dict, Any, List, Optional
import hashlib


# ─────────────────────────────────────────────────────────────────
# KEYWORD DICTIONARIES (deterministic signal extraction)
# ─────────────────────────────────────────────────────────────────

# Premium location keywords — indicate high-demand micro-markets
_PREMIUM_KEYWORDS = [
    "central", "city center", "downtown", "cbd", "prime",
    "sector", "rajpath", "connaught", "bandra", "juhu",
    "indiranagar", "koramangala", "whitefield", "powai",
    "golf course", "cyber city", "mg road", "marine drive",
    "anna nagar", "alwarpet", "jubilee hills", "banjara hills",
    "defence colony", "vasant vihar", "greater kailash",
    "salt lake", "park street", "linking road",
]

# Developing area keywords — growth corridors with moderate demand
_DEVELOPING_KEYWORDS = [
    "extension", "phase", "new", "township", "nagar",
    "enclave", "colony", "heights", "residency", "greens",
    "smart city", "sez", "it park", "tech park", "corridor",
    "hub", "layout", "scheme", "block", "pocket",
]

# Peripheral/rural keywords — lower demand, sparse infrastructure
_PERIPHERAL_KEYWORDS = [
    "village", "rural", "gram", "taluk", "tehsil",
    "outskirts", "bypass", "agricultural", "farmland",
    "remote", "interior", "gaon",
]

# Infrastructure proximity keywords — boost connectivity score
_INFRA_KEYWORDS = [
    "metro", "highway", "expressway", "flyover", "overpass",
    "near mall", "shopping", "hospital", "school", "university",
    "airport", "railway", "station", "bus stand", "ring road",
    "nh", "sh",  # National/State Highway codes
]


# ─────────────────────────────────────────────────────────────────
# HELPER: Deterministic pseudo-variation from address
# ─────────────────────────────────────────────────────────────────

def _deterministic_offset(text: str, scale: float = 5.0) -> float:
    """
    Produces a deterministic float in [-scale, +scale] from an input string.
    Used to add realistic micro-variation without randomness.
    Same input always yields the same output.
    """
    digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
    # Use first 8 hex chars → integer → normalized to [-1.0, +1.0]
    int_val = int(digest[:8], 16)
    normalized = (int_val / 0xFFFFFFFF) * 2.0 - 1.0  # range: [-1.0, +1.0]
    return round(normalized * scale, 2)


def _count_keyword_hits(text: str, keyword_list: list) -> int:
    """Count how many keywords from the list appear in the text (case-insensitive)."""
    text_lower = text.lower()
    return sum(1 for kw in keyword_list if kw in text_lower)


# ─────────────────────────────────────────────────────────────────
# STEP 1: LOCATION INTELLIGENCE ENGINE
# ─────────────────────────────────────────────────────────────────

def calculate_location_score(
    address: Optional[str],
    latitude: Optional[float] = None,
    longitude: Optional[float] = None,
) -> float:
    """
    Computes a location desirability score (0–100) from address keywords
    and optional geo-coordinates.

    Weighted components:
      - Demand proxy   (40%): keyword-based area tier classification
      - Infrastructure (30%): proximity to transport/amenities keywords
      - Neighborhood   (30%): urban vs. suburban vs. rural baseline

    Score is clamped to [20, 95] to avoid unrealistic extremes.
    Missing address defaults to a neutral 50.
    """
    if not address or not address.strip():
        return 50.0

    addr = address.strip()
    addr_lower = addr.lower()

    # ── Demand Proxy (40% weight) ────────────────────────────────
    premium_hits = _count_keyword_hits(addr, _PREMIUM_KEYWORDS)
    developing_hits = _count_keyword_hits(addr, _DEVELOPING_KEYWORDS)
    peripheral_hits = _count_keyword_hits(addr, _PERIPHERAL_KEYWORDS)

    if premium_hits >= 2:
        demand_base = 85.0
    elif premium_hits == 1:
        demand_base = 72.0
    elif developing_hits >= 2:
        demand_base = 60.0
    elif developing_hits == 1:
        demand_base = 52.0
    elif peripheral_hits >= 1:
        demand_base = 30.0
    else:
        # Generic urban address — moderate baseline
        demand_base = 55.0

    # ── Infrastructure Proximity (30% weight) ────────────────────
    infra_hits = _count_keyword_hits(addr, _INFRA_KEYWORDS)
    if infra_hits >= 3:
        infra_score = 90.0
    elif infra_hits == 2:
        infra_score = 78.0
    elif infra_hits == 1:
        infra_score = 65.0
    else:
        infra_score = 45.0

    # ── Neighborhood Quality (30% weight) ────────────────────────
    # Heuristic: addresses with more structured tokens (numbers, sector,
    # block) suggest planned urban areas → higher neighborhood quality.
    has_numbers = any(c.isdigit() for c in addr)
    word_count = len(addr.split())

    if peripheral_hits >= 1:
        neighborhood_score = 35.0
    elif has_numbers and word_count >= 3:
        neighborhood_score = 72.0  # planned urban layout
    elif word_count >= 2:
        neighborhood_score = 60.0  # semi-urban
    else:
        neighborhood_score = 50.0  # unknown density

    # ── Geo-coordinate heuristic (optional bonus) ────────────────
    geo_bonus = 0.0
    if latitude is not None and longitude is not None:
        # Indian metro cities loosely fall between lat 12–29, lon 72–89
        if 12.0 <= latitude <= 29.0 and 72.0 <= longitude <= 89.0:
            geo_bonus = 3.0  # likely urban India
        else:
            geo_bonus = -2.0  # outside typical band

    # ── Weighted Composite ───────────────────────────────────────
    raw_score = (
        demand_base * 0.40 +
        infra_score * 0.30 +
        neighborhood_score * 0.30 +
        geo_bonus
    )

    # Deterministic micro-variation (±3 points based on address hash)
    raw_score += _deterministic_offset(addr, scale=3.0)

    # Clamp to realistic band
    return round(max(20.0, min(95.0, raw_score)), 2)


# ─────────────────────────────────────────────────────────────────
# STEP 2: PROPERTY SCORING ENGINE
# ─────────────────────────────────────────────────────────────────

def calculate_property_score(
    property_type: str,
    size: float,
    age: float,
) -> float:
    """
    Computes a property quality/desirability score (0–100).

    Weighted components:
      - Size utility score     (30%): optimal band 500–1500 sq ft
      - Type desirability      (30%): apartment > villa > commercial > independent
      - Age impact             (40%): newer = better, with realistic decay curve

    Score is clamped to [20, 95].
    """
    # ── Size Utility (30% weight) ────────────────────────────────
    if size < 200:
        size_score = 25.0
    elif size < 500:
        # Linear ramp: 200 → 30, 500 → 55
        size_score = 30.0 + (size - 200) / 300.0 * 25.0
    elif size <= 1500:
        # Optimal band: 500 → 60, 1000 → 85, 1500 → 80
        # Peak at ~1000 sq ft
        if size <= 1000:
            size_score = 60.0 + (size - 500) / 500.0 * 25.0
        else:
            size_score = 85.0 - (size - 1000) / 500.0 * 5.0
    elif size <= 3000:
        # Diminishing returns: 1500 → 78, 3000 → 65
        size_score = 78.0 - (size - 1500) / 1500.0 * 13.0
    elif size <= 5000:
        # Niche segment: 3000 → 63, 5000 → 55
        size_score = 63.0 - (size - 3000) / 2000.0 * 8.0
    else:
        # Very large — highly niche
        size_score = max(40.0, 55.0 - (size - 5000) / 5000.0 * 10.0)

    # ── Type Desirability (30% weight) ───────────────────────────
    type_scores = {
        "apartment":  80.0,   # high standardization, strong liquidity
        "villa":      70.0,   # moderate — desirable but niche buyer pool
        "commercial": 72.0,   # variable but reasonably liquid in metros
        "independent": 60.0,  # lowest — informal markets, title complexity
    }
    ptype = property_type.strip().lower() if property_type else "independent"
    type_score = type_scores.get(ptype, 60.0)

    # Adjust commercial based on size (larger commercial → more institutional)
    if ptype == "commercial":
        if size >= 2000:
            type_score = 82.0  # institutional grade
        elif size < 500:
            type_score = 65.0  # small shop — lower liquidity

    # ── Age Impact (40% weight) ──────────────────────────────────
    # Mirrors a realistic value-age curve for Indian properties.
    if age <= 0:
        age_score = 95.0  # brand new / pre-launch
    elif age <= 2:
        age_score = 92.0
    elif age <= 5:
        age_score = 85.0  # near-new, minimal depreciation
    elif age <= 10:
        # Moderate decline: 5 → 85, 10 → 72
        age_score = 85.0 - (age - 5) / 5.0 * 13.0
    elif age <= 15:
        # Steeper: 10 → 72, 15 → 58
        age_score = 72.0 - (age - 10) / 5.0 * 14.0
    elif age <= 25:
        # Old: 15 → 58, 25 → 42
        age_score = 58.0 - (age - 15) / 10.0 * 16.0
    elif age <= 40:
        # Very old: 25 → 42, 40 → 30
        age_score = 42.0 - (age - 25) / 15.0 * 12.0
    else:
        age_score = max(20.0, 30.0 - (age - 40) / 20.0 * 5.0)

    # ── Weighted Composite ───────────────────────────────────────
    raw_score = (
        size_score * 0.30 +
        type_score * 0.30 +
        age_score  * 0.40
    )

    return round(max(20.0, min(95.0, raw_score)), 2)


# ─────────────────────────────────────────────────────────────────
# STEP 3: MARKET DYNAMICS ENGINE
# ─────────────────────────────────────────────────────────────────

def calculate_market_score(
    location_score: float,
    property_type: str,
    size: float,
) -> float:
    """
    Simulates local supply-demand market dynamics.

    Uses location_score as a demand baseline, then adjusts for:
      - Property standardization (apartments trade faster → +premium)
      - Niche assets (large villas, very large commercial) → -discount
      - Size normalization (mid-size properties are more liquid)

    Correlates with location_score but introduces realistic deviation.
    Score is clamped to [25, 95].
    """
    # ── Demand Baseline (from location) ──────────────────────────
    # Market demand correlates ~0.7 with location quality
    base = location_score * 0.70 + 20.0  # shifts range upward

    # ── Property Type Standardization ────────────────────────────
    ptype = property_type.strip().lower() if property_type else "independent"

    if ptype == "apartment":
        # High standardization → buyers can compare easily → faster absorption
        type_adj = 10.0
    elif ptype == "commercial":
        # Moderate — depends on segment
        if size >= 2000:
            type_adj = 8.0   # institutional demand
        else:
            type_adj = 4.0   # small commercial — fragmented market
    elif ptype == "villa":
        # Niche buyer pool
        if size > 3000:
            type_adj = -10.0  # large luxury villa — very thin market
        else:
            type_adj = -3.0
    elif ptype == "independent":
        type_adj = -5.0      # non-standard, local market only
    else:
        type_adj = 0.0

    # ── Size Normalization ───────────────────────────────────────
    # Mid-size properties (500–2000 sq ft) have deepest buyer pools
    if 500 <= size <= 2000:
        size_adj = 5.0
    elif 200 <= size < 500:
        size_adj = 0.0
    elif 2000 < size <= 4000:
        size_adj = -3.0
    else:
        size_adj = -8.0  # extremely small or large — thin market

    raw_score = base + type_adj + size_adj

    # ── Location-demand correlation check ────────────────────────
    # Good locations inherently sustain higher demand
    if location_score >= 70 and raw_score < 60:
        raw_score = 60.0  # floor for strong locations
    elif location_score < 40 and raw_score > 65:
        raw_score = 65.0  # cap for weak locations

    return round(max(25.0, min(95.0, raw_score)), 2)


# ─────────────────────────────────────────────────────────────────
# STEP 4: LEGAL PROXY SCORE
# ─────────────────────────────────────────────────────────────────

def calculate_legal_score(
    property_type: str,
    age: float,
) -> float:
    """
    Estimates legal/title clarity as a proxy score.

    Logic:
      - Apartment: 80–95 (RERA-regulated, builder documentation)
      - Villa:     70–85 (typically clear, some layout issues)
      - Commercial: 65–85 (variable — depends on zone compliance)
      - Independent: 60–75 (most title ambiguity, older registrations)

    Older properties receive a slight deduction (registration records
    may be less digitized, mutation records incomplete).

    Score is clamped to [40, 95].
    """
    ptype = property_type.strip().lower() if property_type else "independent"

    # ── Base Legal Score by Type ─────────────────────────────────
    base_ranges = {
        "apartment":   (82.0, 93.0),
        "villa":       (72.0, 83.0),
        "commercial":  (68.0, 82.0),
        "independent": (62.0, 73.0),
    }

    low, high = base_ranges.get(ptype, (60.0, 72.0))
    # Use midpoint as base
    base_score = (low + high) / 2.0

    # ── Age-Based Legal Deduction ────────────────────────────────
    # Older properties → older land records → higher risk of
    # incomplete documentation, disputed succession, missing NOCs
    if age <= 5:
        age_penalty = 0.0
    elif age <= 10:
        age_penalty = 2.0
    elif age <= 20:
        age_penalty = 5.0
    elif age <= 30:
        age_penalty = 8.0
    else:
        age_penalty = 12.0

    # ── Type-Specific Adjustments ────────────────────────────────
    # Apartments built after RERA (2016) get a small uplift
    rera_bonus = 0.0
    if ptype == "apartment" and age <= 10:
        rera_bonus = 3.0  # likely RERA-registered

    # Independent houses in old areas have higher mutation risk
    mutation_penalty = 0.0
    if ptype == "independent" and age > 15:
        mutation_penalty = 3.0

    final = base_score - age_penalty + rera_bonus - mutation_penalty

    return round(max(40.0, min(95.0, final)), 2)


# ─────────────────────────────────────────────────────────────────
# STEP 5: CONFIDENCE SCORE
# ─────────────────────────────────────────────────────────────────

def calculate_confidence(
    input_data: Dict[str, Any],
    location_score: float,
    market_score: float,
) -> float:
    """
    Produces a data quality / model confidence score (0.0–1.0).

    Deductions from a base of 1.0:
      - Missing address:             -0.20
      - Missing size:                -0.20
      - Extreme size (<200 or >10000): -0.20
      - Missing property_type:       -0.10
      - Cross-signal inconsistency:  -0.10
        (high location but very low market or vice versa)

    Score is clamped to [0.50, 1.00].
    """
    score = 1.0

    # Missing address
    address = input_data.get("address")
    if not address or not str(address).strip():
        score -= 0.20

    # Missing size
    size = input_data.get("size")
    if size is None:
        score -= 0.20
    elif size < 200 or size > 10000:
        score -= 0.20

    # Missing property type
    ptype = input_data.get("property_type")
    if not ptype or not str(ptype).strip():
        score -= 0.10

    # Missing age
    age = input_data.get("age")
    if age is None:
        score -= 0.10

    # Cross-signal inconsistency
    # If location is strong but market is weak (or vice versa), the
    # signals are conflicting — reduce confidence
    if abs(location_score - market_score) > 35:
        score -= 0.10

    return round(max(0.50, min(1.00, score)), 2)


# ─────────────────────────────────────────────────────────────────
# STEP 6: RISK FLAGS
# ─────────────────────────────────────────────────────────────────

def generate_risk_flags(
    age: float,
    location_score: float,
    property_score: float,
    market_score: float,
    legal_score: float,
    confidence_score: float,
    size: Optional[float] = None,
) -> List[str]:
    """
    Generates human-readable risk flags based on score thresholds.

    Each flag maps to a specific downstream concern for underwriters.
    Flags are actionable — they suggest what needs attention.
    """
    flags = []

    if age > 20:
        flags.append("OLD_PROPERTY: Asset age >20 years — structural depreciation and legal documentation risks are elevated")

    if location_score < 40:
        flags.append("LOW_DEMAND_AREA: Location score <40 — thin buyer pool, extended marketing period expected")

    if property_score < 50:
        flags.append("NON_STANDARD_ASSET: Property score <50 — asset deviates from mainstream market preferences")

    if market_score < 40:
        flags.append("WEAK_RESALE_MARKET: Market score <40 — supply exceeds demand in this micro-market")

    if legal_score < 60:
        flags.append("LEGAL_RISK: Legal proxy score <60 — title verification and encumbrance check recommended")

    if confidence_score < 0.70:
        flags.append("LOW_CONFIDENCE: Data quality score <0.70 — outputs require manual cross-verification")

    if size is not None and size > 5000:
        flags.append("OVERSIZED_ASSET: Size >5000 sq ft — niche market, limited buyer pool, longer exit horizon")

    if size is not None and size < 300:
        flags.append("UNDERSIZED_ASSET: Size <300 sq ft — may not meet minimum lender collateral thresholds")

    if age > 30 and legal_score < 70:
        flags.append("DUAL_RISK_AGE_LEGAL: Old property + weak legal clarity — compounding recovery risk")

    return flags


# ─────────────────────────────────────────────────────────────────
# MASTER FUNCTION: generate_features()
# ─────────────────────────────────────────────────────────────────

def generate_features(input_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Master pipeline — converts raw property inputs into structured
    feature scores for the Collateral Valuation Engine.

    Input:
        {
            address:       str,
            latitude:      float (optional),
            longitude:     float (optional),
            property_type: str ("apartment"|"villa"|"independent"|"commercial"),
            size:          float (sq ft),
            age:           float (years),
        }

    Output:
        {
            location_score:   float (0–100),
            property_score:   float (0–100),
            market_score:     float (0–100),
            legal_score:      float (0–100),
            confidence_score: float (0–1),
            risk_flags:       list[str],
        }
    """
    # ── Extract inputs with safe defaults ────────────────────────
    address       = input_data.get("address", "")
    latitude      = input_data.get("latitude")
    longitude     = input_data.get("longitude")
    property_type = input_data.get("property_type", "independent")
    size          = input_data.get("size", 1000)
    age           = input_data.get("age", 10)

    # ── Step 1: Location Score ───────────────────────────────────
    location_score = calculate_location_score(
        address=address,
        latitude=latitude,
        longitude=longitude,
    )

    # ── Step 2: Property Score ───────────────────────────────────
    property_score = calculate_property_score(
        property_type=property_type,
        size=size,
        age=age,
    )

    # ── Step 3: Market Score ─────────────────────────────────────
    market_score = calculate_market_score(
        location_score=location_score,
        property_type=property_type,
        size=size,
    )

    # ── Step 4: Legal Score ──────────────────────────────────────
    legal_score = calculate_legal_score(
        property_type=property_type,
        age=age,
    )

    # ── Step 5: Confidence Score ─────────────────────────────────
    confidence_score = calculate_confidence(
        input_data=input_data,
        location_score=location_score,
        market_score=market_score,
    )

    # ── Step 6: Risk Flags ───────────────────────────────────────
    risk_flags = generate_risk_flags(
        age=age,
        location_score=location_score,
        property_score=property_score,
        market_score=market_score,
        legal_score=legal_score,
        confidence_score=confidence_score,
        size=size,
    )

    return {
        "location_score":   location_score,
        "property_score":   property_score,
        "market_score":     market_score,
        "legal_score":      legal_score,
        "confidence_score": confidence_score,
        "risk_flags":       risk_flags,
    }


# ─────────────────────────────────────────────────────────────────
# DEMO — FOUR SCENARIOS
# ─────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import json

    _SCENARIOS = [
        {
            "label": "SCENARIO A — Premium Urban Apartment (Best Case)",
            "input": {
                "address": "Flat 12B, Bandra West, Near Metro Station, Mumbai",
                "latitude": 19.0596,
                "longitude": 72.8295,
                "property_type": "apartment",
                "size": 1200,
                "age": 3,
            },
        },
        {
            "label": "SCENARIO B — Developing Suburb Villa (Moderate Case)",
            "input": {
                "address": "Plot 45, Green Heights Extension, Phase 2, Gurgaon",
                "property_type": "villa",
                "size": 2800,
                "age": 12,
            },
        },
        {
            "label": "SCENARIO C — Old Independent House (Weak Case)",
            "input": {
                "address": "House No. 7, Village Road, Gram Panchayat Area",
                "property_type": "independent",
                "size": 800,
                "age": 28,
            },
        },
        {
            "label": "SCENARIO D — Large Commercial Property (Mixed Signals)",
            "input": {
                "address": "Unit 5, IT Park, Sector 62, Near Expressway, Noida",
                "property_type": "commercial",
                "size": 3500,
                "age": 7,
            },
        },
    ]

    for scenario in _SCENARIOS:
        print("\n" + "=" * 70)
        print(f"  {scenario['label']}")
        print("=" * 70)

        print("\n  INPUT:")
        print(f"    {json.dumps(scenario['input'], indent=4).replace(chr(10), chr(10) + '    ')}")

        result = generate_features(scenario["input"])

        print("\n  OUTPUT:")
        print(f"    location_score:   {result['location_score']}")
        print(f"    property_score:   {result['property_score']}")
        print(f"    market_score:     {result['market_score']}")
        print(f"    legal_score:      {result['legal_score']}")
        print(f"    confidence_score: {result['confidence_score']}")
        print(f"    risk_flags:       {result['risk_flags']}")

        # ── Score Correlation Check ──────────────────────────────
        loc = result["location_score"]
        mkt = result["market_score"]
        print(f"\n  CORRELATION CHECK:")
        print(f"    Location->Market gap: {abs(loc - mkt):.1f} pts ({'consistent' if abs(loc - mkt) < 25 else 'divergent - investigate'})")
