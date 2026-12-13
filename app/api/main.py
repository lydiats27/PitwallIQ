from typing import Optional
from fastapi import FastAPI, HTTPException, Query

from app.analytics.stats import (
    load_results, driver_profile, constructor_profile,
    top_drivers, compare_drivers,
)

app = FastAPI(
    title="PitwallIQ API",
    description="Formula 1 analytics. Data covers seasons 1950-2024.",
)

results = load_results()


@app.get("/")
def root():
    return {"message": "PitwallIQ API is running. See /docs for endpoints."}


@app.get("/driver/{name}")
def get_driver(name: str):
    profile = driver_profile(results, name)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Driver '{name}' not found")
    return profile


@app.get("/constructor/{name}")
def get_constructor(name: str):
    profile = constructor_profile(results, name)
    if profile is None:
        raise HTTPException(status_code=404, detail=f"Constructor '{name}' not found")
    return profile


@app.get("/rankings/drivers")
def rankings(metric: str = "wins",
             n: int = Query(10, ge=1, le=50),
             year: Optional[int] = None):
    try:
        return top_drivers(results, metric, n, year)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e))


@app.get("/comparisons/driver")
def compare(a: str, b: str):
    comparison = compare_drivers(results, a, b)
    if comparison is None:
        raise HTTPException(status_code=404, detail="One or both drivers not found")
    return comparison