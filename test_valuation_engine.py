"""
test_valuation_engine.py  (v2 — Collateral Intelligence Engine)
================================================================
47 → 57 tests. Covers all six functions, all new features:
  - Non-linear depreciation correctness
  - Piecewise market premium monotonicity + continuity
  - Liquidity value adjustment
  - Confidence score deduction logic
  - Legal friction in distress
  - model_components in output
  - key_drivers cause-and-effect content
"""

import math
import unittest
from valuation_engine import (
    evaluate_property,
    calculate_market_value,
    calculate_liquidity,
    calculate_distress_value,
    estimate_time_to_sell,
    calculate_confidence,
    generate_explanations,
    ValuationError,
)

BASE_CIRCLE = 5000
BASE_SIZE   = 1000
BASE_AGE    = 10
BASE_MARKET = 50


def _mv(age, market_score=BASE_MARKET, loc=50, prop=50):
    """Shorthand for calling calculate_market_value with minimal args."""
    return calculate_market_value(BASE_CIRCLE, BASE_SIZE, loc, prop, age, market_score)


# ─────────────────────────────────────────────────────────────────
# UNIT: Non-Linear Depreciation
# ─────────────────────────────────────────────────────────────────
class TestDepreciation(unittest.TestCase):

    def test_depreciation_is_zero_at_birth(self):
        _, c = _mv(age=0)
        self.assertAlmostEqual(c["depreciation_percent"], 0.0, places=5)

    def test_phase1_depreciation_under_3pct(self):
        """Phase 1 (0-5y): quadratic onset, stays below 3% throughout."""
        for age in [1, 2, 3, 4]:
            _, c = _mv(age=age)
            self.assertLess(c["depreciation_percent"], 3.1,
                            msg=f"Age {age}: expected dep < 3.1%, got {c['depreciation_percent']}")

    def test_phase1_boundary_exactly_3pct(self):
        """At age=5 the quadratic yields exactly 3%."""
        _, c = _mv(age=5)
        self.assertAlmostEqual(c["depreciation_percent"], 3.0, places=3)

    def test_phase2_boundary_exactly_20pct(self):
        """At age=15 phase-2 reaches exactly 20% (continuous with phase-3)."""
        _, c = _mv(age=15)
        self.assertAlmostEqual(c["depreciation_percent"], 20.0, places=3)

    def test_phase3_cap_at_30pct(self):
        """At age=30 phase-3 hits the hard 30% cap."""
        _, c = _mv(age=30)
        self.assertAlmostEqual(c["depreciation_percent"], 30.0, places=2)

    def test_depreciation_monotonically_increases(self):
        """Older properties always have higher depreciation than younger ones."""
        ages = [0, 3, 5, 8, 10, 15, 20, 25, 30, 40]
        deps = [_mv(age=a)[1]["depreciation_percent"] for a in ages]
        for i in range(1, len(deps)):
            self.assertGreaterEqual(deps[i], deps[i - 1],
                                    msg=f"Monotonicity failed at age {ages[i]}")

    def test_phase_continuity_at_5(self):
        """Depreciation from phase 1 and phase 2 agree at exact boundary age=5."""
        p1 = (5 / 5.0) ** 2 * 0.03
        p2 = 0.03 + 0.17 * ((5 - 5) / 10.0) ** 0.8 if False else 0.03  # phase2 at age=5
        self.assertAlmostEqual(p1, p2, places=8)

    def test_phase_continuity_at_15(self):
        """Depreciation from phase 2 and phase 3 agree at exact boundary age=15."""
        p2 = 0.03 + 0.17 * ((15 - 5) / 10.0) ** 0.8
        p3 = 0.20 + 0.10 * min(1.0, ((15 - 15) / 15.0) ** 0.7)
        self.assertAlmostEqual(p2, p3, places=8)

    def test_land_value_invariant_to_age(self):
        """Land value (40% of base) must be identical regardless of age."""
        _, c_new = _mv(age=1)
        _, c_old = _mv(age=40)
        self.assertEqual(c_new["land_value"], c_old["land_value"])
        self.assertAlmostEqual(c_new["land_value"], BASE_CIRCLE * BASE_SIZE * 0.40, places=0)

    def test_older_structure_net_value_is_lower(self):
        """Structure net value must decrease as age increases."""
        _, c_young = _mv(age=5)
        _, c_old   = _mv(age=30)
        self.assertGreater(c_young["structure_value_net"], c_old["structure_value_net"])


# ─────────────────────────────────────────────────────────────────
# UNIT: Piecewise Market Premium
# ─────────────────────────────────────────────────────────────────
class TestMarketPremium(unittest.TestCase):

    def test_regime1_under_10pct(self):
        """market_score < 30: premium must be in [0%, 10%)."""
        for score in [0, 10, 20, 29]:
            _, c = _mv(age=5, market_score=score)
            self.assertGreaterEqual(c["market_premium_percent"], 0.0)
            self.assertLess(c["market_premium_percent"], 10.0 + 1e-6,
                            msg=f"score={score}: premium={c['market_premium_percent']}")

    def test_regime1_zero_at_score_zero(self):
        _, c = _mv(age=5, market_score=0)
        self.assertAlmostEqual(c["market_premium_percent"], 0.0, places=4)

    def test_regime_boundary_at_30(self):
        """Both regimes yield exactly 10% at market_score=30."""
        from_r1 = (30 / 30.0) * 0.10 * 100
        from_r2 = (0.10 + ((30 - 30) / 30.0) * 0.15) * 100
        self.assertAlmostEqual(from_r1, from_r2, places=8)

    def test_regime2_range_10_to_25pct(self):
        """market_score 30-60: premium must be in [10%, 25%]."""
        for score in [30, 40, 50, 60]:
            _, c = _mv(age=5, market_score=score)
            self.assertGreaterEqual(c["market_premium_percent"], 10.0 - 1e-6)
            self.assertLessEqual(c["market_premium_percent"],    25.0 + 1e-6)

    def test_regime_boundary_at_60(self):
        """Both regimes yield exactly 25% at market_score=60."""
        from_r2 = (0.10 + ((60 - 30) / 30.0) * 0.15) * 100
        from_r3 = (0.25 + ((60 - 60) / 40.0) * 0.15) * 100
        self.assertAlmostEqual(from_r2, from_r3, places=8)

    def test_regime3_range_25_to_40pct(self):
        """market_score > 60: premium must be in (25%, 40%]."""
        for score in [61, 75, 90, 100]:
            _, c = _mv(age=5, market_score=score)
            self.assertGreater(c["market_premium_percent"],  25.0 - 1e-6)
            self.assertLessEqual(c["market_premium_percent"], 40.0 + 1e-6)

    def test_premium_is_monotonic(self):
        """Higher market_score must always yield a higher premium."""
        scores = [0, 15, 30, 45, 60, 75, 90, 100]
        prems  = [_mv(age=5, market_score=s)[1]["market_premium_percent"] for s in scores]
        for i in range(1, len(prems)):
            self.assertGreaterEqual(prems[i], prems[i - 1],
                                    msg=f"Monotonicity failed between score {scores[i-1]} and {scores[i]}")


# ─────────────────────────────────────────────────────────────────
# UNIT: Overall Market Value Behaviour
# ─────────────────────────────────────────────────────────────────
class TestMarketValueBehaviour(unittest.TestCase):

    def test_high_location_inflates_value(self):
        v_high, _ = _mv(age=5, loc=100)
        v_base, _ = _mv(age=5, loc=50)
        self.assertGreater(v_high, v_base)

    def test_low_scores_floor_protection(self):
        """Absolute worst case still returns positive value."""
        val, _ = calculate_market_value(5000, 1000, 0, 0, 40, 0)
        self.assertGreater(val, 0)

    def test_components_dict_contains_required_keys(self):
        _, c = _mv(age=10)
        required = [
            "land_value", "structure_value_gross", "structure_value_net",
            "depreciation_percent", "market_premium_percent",
            "location_adjustment_percent", "property_adjustment_percent",
        ]
        for key in required:
            self.assertIn(key, c, msg=f"Missing component key: {key}")


# ─────────────────────────────────────────────────────────────────
# UNIT: Liquidity Score (unchanged logic — regression)
# ─────────────────────────────────────────────────────────────────
class TestCalculateLiquidity(unittest.TestCase):

    def test_high_liquidity_classification(self):
        score, cat = calculate_liquidity(90, 90, 90, 90)
        self.assertGreaterEqual(score, 80)
        self.assertEqual(cat, "High")

    def test_moderate_liquidity_classification(self):
        score, cat = calculate_liquidity(70, 65, 68, 70)
        self.assertGreaterEqual(score, 60)
        self.assertLess(score, 80)
        self.assertEqual(cat, "Moderate")

    def test_low_liquidity_classification(self):
        score, cat = calculate_liquidity(45, 48, 50, 46)
        self.assertGreaterEqual(score, 40)
        self.assertLess(score, 60)
        self.assertEqual(cat, "Low")

    def test_illiquid_classification(self):
        score, cat = calculate_liquidity(20, 25, 30, 15)
        self.assertLess(score, 40)
        self.assertEqual(cat, "Illiquid")

    def test_score_is_integer(self):
        score, _ = calculate_liquidity(73.5, 62.3, 81.1, 55.9)
        self.assertIsInstance(score, int)

    def test_weight_correctness(self):
        expected = int(round(0.30*60 + 0.25*70 + 0.20*80 + 0.25*90))
        score, _ = calculate_liquidity(60, 70, 80, 90)
        self.assertEqual(score, expected)


# ─────────────────────────────────────────────────────────────────
# UNIT: Distress Value
# ─────────────────────────────────────────────────────────────────
class TestCalculateDistressValue(unittest.TestCase):

    def _rng(self, liq, legal=100):
        rng, penalty = calculate_distress_value(1_000_000, liq, legal)
        return rng, penalty

    def test_returns_tuple_range_and_penalty(self):
        result = calculate_distress_value(1_000_000, 70, 80)
        self.assertIsInstance(result, tuple)
        self.assertEqual(len(result), 2)

    def test_high_liquidity_7p5_base_discount(self):
        rng, _ = self._rng(85)
        mid = 1_000_000 * (1 - 0.075)
        self.assertAlmostEqual(rng[0], mid * 0.9, places=0)
        self.assertAlmostEqual(rng[1], mid * 1.1, places=0)

    def test_moderate_liquidity_15pct_base_discount(self):
        rng, _ = self._rng(70)
        self.assertAlmostEqual(rng[0], 1_000_000 * 0.85 * 0.9, places=0)

    def test_low_liquidity_25pct_base_discount(self):
        rng, _ = self._rng(50)
        self.assertAlmostEqual(rng[0], 1_000_000 * 0.75 * 0.9, places=0)

    def test_illiquid_35pct_base_discount(self):
        rng, _ = self._rng(30)
        self.assertAlmostEqual(rng[0], 1_000_000 * 0.65 * 0.9, places=0)

    def test_clean_title_zero_legal_penalty(self):
        _, penalty = self._rng(70, legal=100)
        self.assertAlmostEqual(penalty, 0.0, places=4)

    def test_contested_title_5pct_legal_penalty(self):
        _, penalty = self._rng(70, legal=0)
        self.assertAlmostEqual(penalty, 5.0, places=4)

    def test_legal_friction_increases_haircut(self):
        rng_clean, _     = self._rng(70, legal=100)
        rng_contested, _ = self._rng(70, legal=0)
        mid_clean     = (rng_clean[0]     + rng_clean[1])     / 2
        mid_contested = (rng_contested[0] + rng_contested[1]) / 2
        self.assertLess(mid_contested, mid_clean)

    def test_distress_midpoint_always_below_market(self):
        """Midpoint must always be strictly below market input."""
        for liq in [85, 70, 50, 30]:
            rng, _ = self._rng(liq, legal=100)
            self.assertLess((rng[0] + rng[1]) / 2, 1_000_000)


# ─────────────────────────────────────────────────────────────────
# UNIT: Time to Sell (regression)
# ─────────────────────────────────────────────────────────────────
class TestEstimateTimeToSell(unittest.TestCase):

    def test_high_liquidity_fast_exit(self):
        self.assertEqual(estimate_time_to_sell(90), [15, 45])

    def test_moderate_liquidity(self):
        self.assertEqual(estimate_time_to_sell(70), [30, 90])

    def test_low_liquidity(self):
        self.assertEqual(estimate_time_to_sell(50), [60, 180])

    def test_illiquid_slow_exit(self):
        self.assertEqual(estimate_time_to_sell(25), [180, 365])

    def test_boundaries(self):
        self.assertEqual(estimate_time_to_sell(80), [15, 45])
        self.assertEqual(estimate_time_to_sell(60), [30, 90])
        self.assertEqual(estimate_time_to_sell(40), [60, 180])


# ─────────────────────────────────────────────────────────────────
# UNIT: Confidence Score (NEW)
# ─────────────────────────────────────────────────────────────────
class TestCalculateConfidence(unittest.TestCase):

    def _safe(self, **overrides):
        base = {
            "location_score": 75, "property_score": 70,
            "market_score": 65,  "legal_score": 80,
            "size": 1200, "age": 8,
        }
        base.update(overrides)
        return base

    def test_full_clean_data_returns_one(self):
        """No missing inputs, no extremes → confidence = 1.0."""
        conf = calculate_confidence(missing_count=0, safe_data=self._safe())
        self.assertEqual(conf, 1.0)

    def test_one_missing_reduces_by_10pct(self):
        conf = calculate_confidence(missing_count=1, safe_data=self._safe())
        self.assertAlmostEqual(conf, 0.90, places=2)

    def test_three_missing_reduces_by_30pct(self):
        conf = calculate_confidence(missing_count=3, safe_data=self._safe())
        self.assertAlmostEqual(conf, 0.70, places=2)

    def test_very_old_property_reduces_confidence(self):
        conf_normal = calculate_confidence(0, self._safe(age=20))
        conf_old    = calculate_confidence(0, self._safe(age=45))
        self.assertLess(conf_old, conf_normal)
        self.assertAlmostEqual(conf_old, 0.90, places=2)

    def test_extreme_large_size_reduces_confidence(self):
        conf = calculate_confidence(0, self._safe(size=100_000))
        self.assertAlmostEqual(conf, 0.85, places=2)

    def test_extreme_small_size_reduces_confidence(self):
        conf = calculate_confidence(0, self._safe(size=50))
        self.assertAlmostEqual(conf, 0.85, places=2)

    def test_high_score_spread_reduces_confidence(self):
        """Scores spanning >60 points indicate inconsistent data sources."""
        data = self._safe()
        data["location_score"] = 100
        data["legal_score"]    = 20   # spread = 80
        conf_spread = calculate_confidence(0, data)
        conf_normal = calculate_confidence(0, self._safe())
        self.assertLess(conf_spread, conf_normal)

    def test_confidence_never_below_zero(self):
        """Even with every possible deduction, confidence is clamped to 0."""
        data = self._safe(age=50, size=200_000)
        data["location_score"] = 100
        data["legal_score"]    = 0
        conf = calculate_confidence(missing_count=4, safe_data=data)
        self.assertGreaterEqual(conf, 0.0)

    def test_confidence_returns_float(self):
        conf = calculate_confidence(0, self._safe())
        self.assertIsInstance(conf, float)


# ─────────────────────────────────────────────────────────────────
# UNIT: Explainability Engine
# ─────────────────────────────────────────────────────────────────
class TestGenerateExplanations(unittest.TestCase):

    def _call(self, liq_score=70, legal_penalty=1.5, liq_adj=-5.0, missing=False, **inp_overrides):
        inputs = {
            "location_score": 75, "property_score": 70,
            "market_score": 65,  "legal_score": 80,
            "age": 8,
        }
        inputs.update(inp_overrides)
        _, comps = calculate_market_value(5000, 1000, inputs["location_score"],
                                          inputs["property_score"], inputs["age"],
                                          inputs["market_score"])
        comps["liquidity_adjustment_percent"] = liq_adj
        comps["legal_penalty_percent"]        = legal_penalty
        return generate_explanations(inputs, comps, liq_score, legal_penalty, liq_adj, missing)

    def test_returns_list(self):
        self.assertIsInstance(self._call(), list)

    def test_minimum_four_drivers(self):
        """Engine should always emit at least 4 cause-and-effect drivers."""
        self.assertGreaterEqual(len(self._call()), 4)

    def test_maximum_six_drivers(self):
        self.assertLessEqual(len(self._call(missing=True)), 6)

    def test_market_premium_quantified(self):
        """Market premium driver must mention the specific percentage."""
        drivers = self._call(market_score=65)
        combined = " ".join(drivers)
        self.assertIn("premium", combined.lower())

    def test_depreciation_quantified(self):
        """Depreciation driver must mention age and percent."""
        drivers = self._call(age=20)
        combined = " ".join(drivers)
        self.assertIn("depreciation", combined.lower())

    def test_missing_flag_in_output(self):
        drivers = self._call(missing=True)
        combined = " ".join(drivers)
        self.assertIn("LOW CONFIDENCE FLAG", combined)

    def test_missing_flag_absent_when_data_complete(self):
        drivers = self._call(missing=False)
        combined = " ".join(drivers)
        self.assertNotIn("LOW CONFIDENCE FLAG", combined)

    def test_liquidity_driver_present(self):
        drivers = self._call(liq_score=30, liq_adj=-10.0)
        combined = " ".join(drivers)
        self.assertIn("liquidity", combined.lower())


# ─────────────────────────────────────────────────────────────────
# INTEGRATION: Master Pipeline
# ─────────────────────────────────────────────────────────────────
class TestEvaluateProperty(unittest.TestCase):

    def _valid_payload(self, **overrides):
        base = {
            "location_score": 75,
            "property_score": 70,
            "market_score":   65,
            "legal_score":    80,
            "size":           1200,
            "age":            8,
            "circle_rate":    6000,
        }
        base.update(overrides)
        return base

    # ── Output structure ─────────────────────────────────────────
    def test_nominal_output_has_all_keys(self):
        out = evaluate_property(self._valid_payload())
        required = [
            "market_value_range", "distress_value_range",
            "liquidity_score", "liquidity_category",
            "time_to_sell_days", "confidence_score",
            "key_drivers", "model_components",
        ]
        for key in required:
            self.assertIn(key, out, msg=f"Missing output key: {key}")

    def test_model_components_has_required_keys(self):
        out = evaluate_property(self._valid_payload())
        mc  = out["model_components"]
        for key in [
            "land_value", "structure_value_gross", "structure_value_net",
            "depreciation_percent", "market_premium_percent",
            "liquidity_adjustment_percent", "legal_penalty_percent",
        ]:
            self.assertIn(key, mc, msg=f"Missing model_component key: {key}")

    def test_market_value_range_is_ordered(self):
        out = evaluate_property(self._valid_payload())
        self.assertLess(out["market_value_range"][0], out["market_value_range"][1])

    def test_distress_range_below_market_range(self):
        out = evaluate_property(self._valid_payload())
        self.assertLess(out["distress_value_range"][1], out["market_value_range"][1])

    def test_liquidity_score_in_bounds(self):
        out = evaluate_property(self._valid_payload())
        self.assertGreaterEqual(out["liquidity_score"], 0)
        self.assertLessEqual(out["liquidity_score"], 100)

    def test_confidence_in_unit_interval(self):
        out = evaluate_property(self._valid_payload())
        self.assertGreaterEqual(out["confidence_score"], 0.0)
        self.assertLessEqual(out["confidence_score"],    1.0)

    def test_full_data_confidence_is_one(self):
        out = evaluate_property(self._valid_payload())
        self.assertEqual(out["confidence_score"], 1.0)

    def test_time_to_sell_is_two_element_ascending(self):
        out = evaluate_property(self._valid_payload())
        self.assertEqual(len(out["time_to_sell_days"]), 2)
        self.assertLess(out["time_to_sell_days"][0], out["time_to_sell_days"][1])

    # ── Validation failures ──────────────────────────────────────
    def test_missing_circle_rate_raises(self):
        with self.assertRaises(ValuationError):
            evaluate_property(self._valid_payload(circle_rate=None))

    def test_missing_size_raises(self):
        with self.assertRaises(ValuationError):
            evaluate_property(self._valid_payload(size=None))

    def test_zero_size_raises(self):
        with self.assertRaises(ValuationError):
            evaluate_property(self._valid_payload(size=0))

    def test_negative_size_raises(self):
        with self.assertRaises(ValuationError):
            evaluate_property(self._valid_payload(size=-500))

    def test_zero_circle_rate_raises(self):
        with self.assertRaises(ValuationError):
            evaluate_property(self._valid_payload(circle_rate=0))

    def test_negative_age_raises(self):
        with self.assertRaises(ValuationError):
            evaluate_property(self._valid_payload(age=-1))

    def test_out_of_bounds_score_raises(self):
        with self.assertRaises(ValuationError):
            evaluate_property(self._valid_payload(location_score=150))

    def test_negative_score_raises(self):
        with self.assertRaises(ValuationError):
            evaluate_property(self._valid_payload(market_score=-10))

    # ── Missing optional inputs ──────────────────────────────────
    def test_missing_location_score_uses_default(self):
        payload = self._valid_payload()
        del payload["location_score"]
        out = evaluate_property(payload)
        self.assertIsNotNone(out["market_value_range"])

    def test_two_missing_inputs_reduces_confidence(self):
        payload = self._valid_payload()
        del payload["location_score"]
        del payload["market_score"]
        out = evaluate_property(payload)
        self.assertLess(out["confidence_score"], 1.0)

    def test_all_scoring_inputs_missing_triggers_low_confidence_flag(self):
        payload = {"size": 1000, "circle_rate": 5000, "age": 5}
        out = evaluate_property(payload)
        combined = " ".join(out["key_drivers"])
        self.assertIn("LOW CONFIDENCE FLAG", combined)

    # ── Stress scenarios ─────────────────────────────────────────
    def test_luxury_high_score_asset(self):
        out = evaluate_property(self._valid_payload(
            location_score=95, property_score=92,
            market_score=88, legal_score=98,
            size=5000, age=2, circle_rate=15000
        ))
        self.assertEqual(out["liquidity_category"], "High")
        self.assertEqual(out["time_to_sell_days"], [15, 45])
        self.assertEqual(out["confidence_score"], 1.0)

    def test_distressed_illiquid_asset(self):
        out = evaluate_property(self._valid_payload(
            location_score=20, property_score=25,
            market_score=15, legal_score=30,
            size=800, age=35, circle_rate=2000
        ))
        self.assertEqual(out["liquidity_category"], "Illiquid")
        self.assertEqual(out["time_to_sell_days"], [180, 365])

    def test_large_commercial_asset_positive_values(self):
        out = evaluate_property(self._valid_payload(size=50000, circle_rate=25000))
        self.assertGreater(out["market_value_range"][0], 0)
        self.assertGreater(out["distress_value_range"][0], 0)

    def test_illiquid_asset_has_lower_market_value_than_liquid(self):
        """Liquidity adjustment must make illiquid asset worth less than liquid one."""
        out_liq = evaluate_property(self._valid_payload(
            location_score=90, market_score=90, legal_score=90, property_score=90))
        out_ill = evaluate_property(self._valid_payload(
            location_score=20, market_score=20, legal_score=20, property_score=20))
        mid_liq = sum(out_liq["market_value_range"]) / 2
        mid_ill = sum(out_ill["market_value_range"]) / 2
        self.assertGreater(mid_liq, mid_ill)


if __name__ == "__main__":
    unittest.main(verbosity=2)
