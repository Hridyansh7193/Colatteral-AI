"""
api.py
======
FastAPI REST wrapper for the Collateral Valuation Engine.

Endpoints:
  POST /api/v1/evaluate        → single property evaluation
  POST /api/v1/evaluate/batch  → portfolio batch evaluation (list of assets)
  GET  /api/v1/health          → liveness probe

Run:
  pip install fastapi uvicorn
  uvicorn api:app --reload --port 8000
"""

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator
import time
import uuid
from typing import List, Optional

from valuation_engine import evaluate_property, ValuationError
from lending_decision_engine import evaluate_property_full


# ─────────────────────────────────────────────────────────────────
# Pydantic Models (Request ↔ Response Schemas)
# ─────────────────────────────────────────────────────────────────

class PropertyInput(BaseModel):
    location_score: Optional[float] = Field(None, ge=0, le=100, description="Location desirability score (0–100)")
    property_score: Optional[float] = Field(None, ge=0, le=100, description="Physical property condition score (0–100)")
    market_score: Optional[float] = Field(None, ge=0, le=100, description="Local demand/market heat score (0–100)")
    legal_score: Optional[float] = Field(None, ge=0, le=100, description="Legal/title clarity score (0–100)")
    size: float = Field(..., gt=0, description="Property area in sq. ft or sq. m (must be > 0)")
    age: Optional[float] = Field(None, description="Property age in years")
    circle_rate: float = Field(..., gt=0, description="Government circle rate per unit area (must be > 0)")


class ValuationResponse(BaseModel):
    request_id: str
    timestamp_utc: str
    market_value_range: List[float]
    distress_value_range: List[float]
    liquidity_score: int
    liquidity_category: str
    time_to_sell_days: List[int]
    key_drivers: List[str]
    processing_ms: float


class BatchPropertyInput(BaseModel):
    assets: List[PropertyInput] = Field(..., min_length=1, max_length=500)


class BatchValuationItem(BaseModel):
    index: int
    request_id: str
    status: str          # "success" | "error"
    result: Optional[dict] = None
    error: Optional[str] = None


class BatchValuationResponse(BaseModel):
    batch_id: str
    timestamp_utc: str
    total_assets: int
    success_count: int
    failure_count: int
    results: List[BatchValuationItem]
    total_processing_ms: float


# ─────────────────────────────────────────────────────────────────
# App Initialization
# ─────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Collateral Intelligence + Lending Decision System",
    description=(
        "Production-grade collateral valuation and credit decision engine. "
        "Computes market value ranges, distress values, liquidity scoring, "
        "lending recommendations (LTV, risk tier, lendability), and "
        "explainable key drivers. Use /evaluate/full for complete decision output."
    ),
    version="2.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
)


# ─────────────────────────────────────────────────────────────────
# Exception Handler
# ─────────────────────────────────────────────────────────────────

@app.exception_handler(ValuationError)
async def valuation_error_handler(request: Request, exc: ValuationError):
    return JSONResponse(
        status_code=422,
        content={"error": "Valuation Constraint Failure", "detail": str(exc)},
    )


# ─────────────────────────────────────────────────────────────────
# Routes
# ─────────────────────────────────────────────────────────────────

@app.get("/api/v1/health", tags=["System"])
def health_check():
    """Liveness probe for load balancers / orchestration."""
    return {"status": "ok", "engine": "CollateralIntelligenceEngine", "version": "2.0.0"}


@app.post("/api/v1/evaluate", tags=["Valuation"])
def evaluate_single(payload: PropertyInput):
    """
    Evaluate a single property asset (valuation only — no decision layer).

    Returns market value range, distress value, liquidity score, confidence,
    time-to-sell estimate, explainable key drivers, and model components.
    """
    t0 = time.perf_counter()
    input_dict = payload.model_dump()

    try:
        result = evaluate_property(input_dict)
    except ValuationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal engine failure: {str(e)}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
    return {"request_id": str(uuid.uuid4()),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "processing_ms": elapsed_ms, **result}


@app.post("/api/v1/evaluate/full", tags=["Decision Intelligence"])
def evaluate_full(payload: PropertyInput):
    """
    **Complete Collateral Intelligence Pipeline** — recommended endpoint.

    Returns everything from /evaluate PLUS:
    - `lending_recommendation` — risk tier (low/medium/high), LTV cap, lendability flag,
      risk color (GREEN/YELLOW/RED), and step-by-step reasoning.
    - `decision_summary`       — four executive-readable fields (valuation basis,
      liquidity status, recovery outlook, overall risk).
    - `one_line_insight`       — single judge-facing sentence summarising the collateral.
    """
    t0 = time.perf_counter()
    input_dict = payload.model_dump()

    try:
        result = evaluate_property_full(input_dict)
    except ValuationError as e:
        raise HTTPException(status_code=422, detail=str(e))
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Internal engine failure: {str(e)}")

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)
    return {"request_id": str(uuid.uuid4()),
            "timestamp_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "processing_ms": elapsed_ms, **result}


@app.post("/api/v1/evaluate/batch", response_model=BatchValuationResponse, tags=["Valuation"])
def evaluate_batch(payload: BatchPropertyInput):
    """
    Evaluate a portfolio of property assets in a single call.

    Each asset is evaluated independently. Failures are isolated — one bad
    asset does not abort the entire batch. Returns aggregate pass/fail stats.
    """
    t0 = time.perf_counter()
    batch_id = str(uuid.uuid4())
    results: List[BatchValuationItem] = []
    success_count = 0
    failure_count = 0

    for idx, asset in enumerate(payload.assets):
        req_id = str(uuid.uuid4())
        input_dict = asset.model_dump()
        try:
            result = evaluate_property(input_dict)
            results.append(BatchValuationItem(
                index=idx,
                request_id=req_id,
                status="success",
                result=result,
            ))
            success_count += 1
        except (ValuationError, Exception) as e:
            results.append(BatchValuationItem(
                index=idx,
                request_id=req_id,
                status="error",
                error=str(e),
            ))
            failure_count += 1

    elapsed_ms = round((time.perf_counter() - t0) * 1000, 3)

    return BatchValuationResponse(
        batch_id=batch_id,
        timestamp_utc=time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        total_assets=len(payload.assets),
        success_count=success_count,
        failure_count=failure_count,
        results=results,
        total_processing_ms=elapsed_ms,
    )
