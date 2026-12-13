import json
from pathlib import Path
import pandas as pd

from app.analytics.stats import load_results, driver_profile, constructor_profile

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / "data" / "raw"
OUT = ROOT / "vector_store"


def load_tables():
    return {f.stem: pd.read_csv(f, na_values="\\N") for f in RAW.glob("*.csv")}


def get_champions(tables):
    """Drivers' champion per year = P1 in the standings after the final round."""
    races = tables["races"][["raceId", "year", "round"]]
    ds = tables["driver_standings"].merge(races, on="raceId")
    last = ds[ds["round"] == ds.groupby("year")["round"].transform("max")]
    champs = last[last["position"] == 1][["year", "driverId"]]
    drivers = tables["drivers"].copy()
    drivers["driver_name"] = drivers["forename"] + " " + drivers["surname"]
    return champs.merge(drivers[["driverId", "driver_name"]], on="driverId")


def driver_docs(results, tables, champs):
    drivers = tables["drivers"].copy()
    drivers["driver_name"] = drivers["forename"] + " " + drivers["surname"]
    dob = dict(zip(drivers["driver_name"], drivers["dob"]))
    titles = champs.groupby("driver_name")["year"].apply(lambda s: sorted(s.tolist()))

    docs = []
    for name in results["driver_name"].dropna().unique():
        p = driver_profile(results, name)
        won = titles.get(name, [])
        title_txt = (f"World Champion {len(won)} time(s): {', '.join(map(str, won))}."
                     if won else "Has not won a Drivers' World Championship.")
        text = (
            f"{p['driver']} is a {p['nationality']} Formula 1 driver (born {dob.get(name)}). "
            f"Active from {p['first_season']} to {p['last_season']}, with {p['races']} race entries, "
            f"{p['wins']} wins, {p['podiums']} podiums and {p['points']} career points "
            f"(points systems changed over the years). Teams: {', '.join(p['teams'])}. {title_txt}"
        )
        docs.append({"id": f"driver:{name}", "type": "driver", "text": text})
    return docs


def constructor_docs(results):
    docs = []
    for name in results["constructor_name"].dropna().unique():
        p = constructor_profile(results, name)
        text = (
            f"{p['constructor']} is a Formula 1 constructor that competed from {p['first_season']} "
            f"to {p['last_season']}, entering {p['races_entered']} races. It has {p['wins']} wins, "
            f"{p['podiums']} podiums and {p['points']} points, using {p['drivers_used']} different drivers."
        )
        docs.append({"id": f"constructor:{name}", "type": "constructor", "text": text})
    return docs


def season_docs(results, champs):
    champion = dict(zip(champs["year"], champs["driver_name"]))
    n_races = results.groupby("year")["raceId"].nunique()
    wins = (results[results["is_win"]].groupby(["year", "driver_name"]).size()
            .reset_index(name="wins").sort_values(["year", "wins"], ascending=[True, False]))
    top = wins.groupby("year").first()

    docs = []
    for year in sorted(n_races.index):
        text = f"The {year} Formula 1 season had {n_races[year]} races."
        if year in champion:
            text += f" The Drivers' Champion was {champion[year]}."
        if year in top.index:
            text += (f" The driver with the most race wins was {top.loc[year, 'driver_name']} "
                     f"with {int(top.loc[year, 'wins'])}.")
        docs.append({"id": f"season:{year}", "type": "season", "text": text})
    return docs


def race_docs(results):
    docs = []
    for race_id, g in results.groupby("raceId"):
        first = g.iloc[0]
        text = (f"The {int(first['year'])} {first['race_name']} was round {int(first['round'])} "
                f"of the season, held on {first['date']:%Y-%m-%d}.")
        winners = g[g["position"] == 1]
        if not winners.empty:
            who = " and ".join(winners["driver_name"])
            team = " / ".join(winners["constructor_name"].unique())
            text += f" It was won by {who} driving for {team}."
        poles = g[g["grid"] == 1]
        if not poles.empty:
            text += f" Pole position (grid 1) went to {' and '.join(poles['driver_name'])}."
        docs.append({"id": f"race:{race_id}", "type": "race", "text": text})
    return docs


def main():
    tables = load_tables()
    results = load_results()
    champs = get_champions(tables)

    docs = (driver_docs(results, tables, champs) + constructor_docs(results)
            + season_docs(results, champs) + race_docs(results))

    OUT.mkdir(exist_ok=True)
    (OUT / "documents.json").write_text(json.dumps(docs, ensure_ascii=False, indent=1), encoding="utf-8")

    counts = pd.Series([d["type"] for d in docs]).value_counts().to_dict()
    print(f"Saved {len(docs)} documents: {counts}")


if __name__ == "__main__":
    main()