import pytest
from app.analytics.stats import (
    load_results, driver_profile, constructor_profile,
    top_drivers, compare_drivers,
)


@pytest.fixture(scope="module")
def results():
    return load_results()


def test_hamilton_career_numbers(results):
    p = driver_profile(results, "Lewis Hamilton")
    assert p["wins"] == 105
    assert p["podiums"] == 202
    assert p["first_season"] == 2007


def test_verstappen_career_numbers(results):
    p = driver_profile(results, "Max Verstappen")
    assert p["wins"] == 63
    assert p["podiums"] == 112


def test_driver_lookup_is_case_insensitive(results):
    assert driver_profile(results, "lewis hamilton")["wins"] == 105


def test_unknown_driver_returns_none(results):
    assert driver_profile(results, "Not A Driver") is None


def test_ferrari_podiums_not_double_counted(results):
    # Regression test: shared drives in the 1950s once inflated this to 841
    p = constructor_profile(results, "Ferrari")
    assert p["podiums"] == 829
    assert p["first_season"] == 1950


def test_top_drivers_wins_order(results):
    top = top_drivers(results, "wins", 3)
    assert top[0]["driver"] == "Lewis Hamilton"
    assert [d["wins"] for d in top] == sorted([d["wins"] for d in top], reverse=True)


def test_invalid_metric_raises(results):
    with pytest.raises(ValueError):
        top_drivers(results, "speed")


def test_comparison_adds_up(results):
    c = compare_drivers(results, "Lewis Hamilton", "Nico Rosberg")
    assert c["a_finished_ahead"] + c["b_finished_ahead"] == c["both_classified"]
    assert c["both_classified"] <= c["shared_races"]