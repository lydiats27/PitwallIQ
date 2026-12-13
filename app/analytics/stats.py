
from pathlib import Path
import pandas as pd

DATA = Path(__file__).resolve().parents[2] / "data" / "processed" / "results_master.csv"


def load_results():
    return pd.read_csv(DATA, parse_dates=["date"])


def driver_profile(results, name):
    d = results[results["driver_name"].str.lower() == name.lower()]

    if d.empty:
        return None

    return {
        "driver": d["driver_name"].iloc[0],
        "nationality": d["nationality"].iloc[0],
        "races": int(len(d)),
        "wins": int(d["is_win"].sum()),
        "podiums": int(d["is_podium"].sum()),
        "points": float(d["points"].sum()),
        "first_season": int(d["year"].min()),
        "last_season": int(d["year"].max()),
        "teams": sorted(d["constructor_name"].unique().tolist()),
    }

def constructor_profile(results, name):
    c = results[results["constructor_name"].str.lower() == name.lower()]
    if c.empty:
        return None

    # Shared drives (mostly 1950s): two driver rows for one car with the same
    # finishing position. Keep one row per car per race for win/podium counts.
    cars = (
        c.dropna(subset=["position"])
        .drop_duplicates(subset=["raceId", "constructorId", "position"])
    )

    return {
        "constructor": c["constructor_name"].iloc[0],
        "races_entered": int(c["raceId"].nunique()),
        "wins": int((cars["position"] == 1).sum()),
        "podiums": int((cars["position"] <= 3).sum()),
        "points": float(c["points"].sum()),
        "first_season": int(c["year"].min()),
        "last_season": int(c["year"].max()),
        "drivers_used": int(c["driver_name"].nunique()),
    }


def top_drivers(results, metric="wins", n=10, year=None):
    columns = {"wins": "is_win", "podiums": "is_podium", "points": "points"}
    if metric not in columns:
        raise ValueError(f"metric must be one of {list(columns)}")

    df = results if year is None else results[results["year"] == year]
    totals = df.groupby("driver_name")[columns[metric]].sum().sort_values(ascending=False).head(n)
    return [{"driver": name, metric: float(v) if metric == "points" else int(v)}
            for name, v in totals.items()]


def compare_drivers(results, name_a, name_b):
    a = driver_profile(results, name_a)
    b = driver_profile(results, name_b)
    if a is None or b is None:
        return None

    ra = results[results["driver_name"].str.lower() == name_a.lower()]
    rb = results[results["driver_name"].str.lower() == name_b.lower()]

    # Races where both drivers took part
    shared = ra[["raceId", "position"]].merge(rb[["raceId", "position"]], on="raceId", suffixes=("_a", "_b"))
    # Races where both were classified (have a finishing position)
    both = shared.dropna()

    return {
        "driver_a": a,
        "driver_b": b,
        "shared_races": int(len(shared)),
        "both_classified": int(len(both)),
        "a_finished_ahead": int((both["position_a"] < both["position_b"]).sum()),
        "b_finished_ahead": int((both["position_b"] < both["position_a"]).sum()),
    }