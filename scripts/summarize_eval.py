from pathlib import Path
import pandas as pd
import sys

name = sys.argv[1] if len(sys.argv) > 1 else "results"
df = pd.read_csv(Path(__file__).resolve().parents[1] / "eval" / f"{name}.csv", dtype=str).fillna("")


def acc(d, col):
    d = d[d[col].isin(["PASS", "FAIL"])]
    return int((d[col] == "PASS").sum()), len(d)


p, n = acc(df, "pipeline_final")
print(f"Pipeline overall: {p}/{n} = {p / n:.0%}")
print(f"Errors to rerun: {(df['pipeline_final'] == 'ERROR').sum()}\n")

print("By category (pipeline):")
for cat, g in df.groupby("category", sort=False):
    a, b = acc(g, "pipeline_final")
    print(f"  {cat:<12} {a}/{b}")

ans = df[df["must_refuse"].str.lower() != "yes"]
pa, na = acc(ans, "pipeline_final")
ba, nb = acc(ans, "baseline_final")
print("\nAnswerable questions only (same questions for both):")
print(f"  Pipeline:  {pa}/{na}")
if nb:
    print(f"  LLM alone: {ba}/{nb}")