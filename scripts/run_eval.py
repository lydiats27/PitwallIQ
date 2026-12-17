import argparse
import re
import sys
import time
import unicodedata
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

import pandas as pd
from fastapi.testclient import TestClient

from app.api.main import app
from app.rag.llm import ask_llm_baseline, LLMError

QUESTIONS = ROOT / "eval" / "heldout.csv"
RESULTS = ROOT / "eval" / "results.csv"
REFUSAL_MARKERS = ["don't have that information", "cannot be answered",
                   "cannot compute", "can't answer"]


def norm(text):
    text = str(text).replace("\u2019", "'")
    text = unicodedata.normalize("NFKD", text).encode("ascii", "ignore").decode()
    return re.sub(r"(?<=\d),(?=\d)", "", text.lower())


def passes(answer, expected, must_refuse):
    a = norm(answer)
    if must_refuse:
        return any(m in a for m in REFUSAL_MARKERS)
    return all(norm(e.strip()) in a for e in expected.split("|") if e.strip())


def verdict(answer, expected, must_refuse):
    if answer.startswith("ERROR"):
        return "ERROR"
    return "PASS" if passes(answer, expected, must_refuse) else "FAIL"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=6.0, help="seconds between API calls")
    ap.add_argument("--no-baseline", action="store_true", help="skip the LLM-alone comparison")
    ap.add_argument("--set", default="questions", help="CSV name in eval/ without .csv")
    args = ap.parse_args()

    qs = pd.read_csv(ROOT / "eval" / f"{args.set}.csv", dtype=str).fillna("")
    results_path = RESULTS if args.set == "questions" else ROOT / "eval" / f"results_{args.set}.csv"
    answerable = qs["must_refuse"].str.lower() != "yes"
    missing = qs[answerable & (qs["expected"].str.contains("FILL") | (qs["expected"].str.strip() == ""))]
    if len(missing):
        sys.exit(f"Fill in 'expected' from an outside source for question ids: {list(missing['id'])}")

    client = TestClient(app)

    def pipeline(question):
        r = None
        for _ in range(3):
            r = client.post("/chat", json={"question": question})
            if r.status_code == 200:
                return r.json()
            time.sleep(20)
        return {"answer": f"ERROR {r.status_code}", "intent": "", "sources": [], "used_llm": False}

    def baseline(question):
        last = ""
        for _ in range(3):
            try:
                return ask_llm_baseline(question)
            except LLMError as e:
                last = str(e)[:80]
                time.sleep(20)
        return f"ERROR {last}"

    rows = []
    for _, q in qs.iterrows():
        refuse = q["must_refuse"].strip().lower() == "yes"

        out = pipeline(q["question"])
        if out.get("used_llm"):
            time.sleep(args.delay)
        p_auto = verdict(out["answer"], q["expected"], refuse)

        b_ans, b_auto = "", "n/a"
        if not args.no_baseline and not refuse:
            b_ans = baseline(q["question"])
            time.sleep(args.delay)
            b_auto = verdict(b_ans, q["expected"], False)

        rows.append({
            "id": q["id"], "category": q["category"], "question": q["question"],
            "expected": q["expected"], "must_refuse": q["must_refuse"],
            "intent": out["intent"], "sources": ";".join(out["sources"]),
            "pipeline_answer": out["answer"], "pipeline_auto": p_auto, "pipeline_final": p_auto,
            "baseline_answer": b_ans, "baseline_auto": b_auto, "baseline_final": b_auto,
        })
        pd.DataFrame(rows).to_csv(results_path, index=False)  # saved after every question
        print(f"{q['id']:>3} {q['category']:<12} pipeline={p_auto:<6} baseline={b_auto}")


if __name__ == "__main__":
    main()
