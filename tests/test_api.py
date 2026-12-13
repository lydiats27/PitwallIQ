from fastapi.testclient import TestClient
from app.api.main import app

client = TestClient(app)


def test_root():
    assert client.get("/").status_code == 200


def test_driver_ok():
    r = client.get("/driver/Lewis Hamilton")
    assert r.status_code == 200
    assert r.json()["wins"] == 105


def test_driver_not_found():
    assert client.get("/driver/Nico").status_code == 404


def test_constructor_ok():
    r = client.get("/constructor/Ferrari")
    assert r.status_code == 200
    assert r.json()["podiums"] == 829


def test_rankings_ok():
    r = client.get("/rankings/drivers", params={"metric": "wins", "n": 3})
    assert r.status_code == 200
    assert len(r.json()) == 3


def test_rankings_bad_metric():
    assert client.get("/rankings/drivers", params={"metric": "speed"}).status_code == 400


def test_comparison_ok():
    r = client.get("/comparisons/driver", params={"a": "Lewis Hamilton", "b": "Nico Rosberg"})
    assert r.status_code == 200


def test_comparison_unknown_driver():
    r = client.get("/comparisons/driver", params={"a": "Lewis Hamilton", "b": "Nobody"})
    assert r.status_code == 404