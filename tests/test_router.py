import pytest
from app.analytics.stats import load_results
from app.rag.router import EntityFinder, route


@pytest.fixture(scope="module")
def finder():
    return EntityFinder(load_results())


def test_compare_two_drivers(finder):
    plan = route("Compare Hamilton and Verstappen", finder)
    assert plan["intent"] == "compare"
    assert plan["drivers"] == ["Lewis Hamilton", "Max Verstappen"]


def test_vs_without_compare_word(finder):
    assert route("Hamilton vs Rosberg", finder)["intent"] == "compare"


def test_typo_is_corrected(finder):
    assert route("Tell me about Verstapen", finder)["drivers"] == ["Max Verstappen"]


def test_ranking_all_time(finder):
    plan = route("Who has the most wins?", finder)
    assert plan["intent"] == "ranking" and plan["metric"] == "wins"


def test_ranking_with_n_and_year(finder):
    plan = route("Top 3 drivers by podiums in 2019", finder)
    assert plan["intent"] == "ranking"
    assert plan["n"] == 3 and plan["years"] == [2019] and plan["metric"] == "podiums"


def test_team_ranking_is_unsupported(finder):
    assert route("Which team has the most wins?", finder)["intent"] == "unsupported"


def test_out_of_range_year(finder):
    assert route("Who won the 2030 championship?", finder)["intent"] == "out_of_range"


def test_constructor_detected(finder):
    assert route("How many wins does Ferrari have?", finder)["constructors"] == ["Ferrari"]


def test_race_question_is_lookup(finder):
    plan = route("Who won the 2021 Abu Dhabi Grand Prix?", finder)
    assert plan["intent"] == "lookup" and plan["years"] == [2021]