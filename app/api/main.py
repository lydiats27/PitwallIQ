from pydantic import BaseModel, Field
from app.rag.retriever import Retriever
from app.rag.router import EntityFinder
from app.rag.context import build_context
from app.rag.llm import ask_llm, LLMError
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

finder = EntityFinder(results)
retriever = Retriever()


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

class ChatRequest(BaseModel):
    question: str = Field(..., min_length=3, max_length=300)


@app.post("/chat")
def chat(req: ChatRequest):
    ctx = build_context(req.question, finder, results, retriever)

    # Out-of-range and unsupported questions get a fixed answer, with no LLM call
    if ctx["intent"] in ("out_of_range", "unsupported"):
        return {"answer": ctx["facts"][0], "intent": ctx["intent"],
                "sources": [], "used_llm": False}

    try:
        answer = ask_llm(req.question, ctx["facts"])
    except LLMError as e:
        raise HTTPException(status_code=502, detail=str(e))

    return {"answer": answer, "intent": ctx["intent"],
            "sources": ctx["sources"], "used_llm": True}