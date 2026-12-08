import io

import pytest

from app import app
from ml import data

GOOD = dict(age=30, income=60000, existing_emi=5000, loan_amount=500000, rate=11.5, tenure=60,
            employment_years=5, credit_score=780, late_payments=0,
            employment_type="Salaried", home_ownership="Owned")


@pytest.fixture
def client():
    return app.test_client()


@pytest.mark.parametrize("path", ["/", "/predict", "/score", "/emi", "/batch", "/insights", "/health", "/sample.csv"])
def test_pages(client, path):
    assert client.get(path).status_code == 200


def test_risky_applicant_scores_higher(client):
    good = client.post("/api/predict", json=GOOD).get_json()
    risky = client.post("/api/predict", json={**GOOD, "credit_score": 520, "late_payments": 6, "existing_emi": 25000}).get_json()
    assert risky["probability"] > good["probability"]


@pytest.mark.parametrize("change", [{"income": 0}, {"credit_score": "abc"}, {"home_ownership": "Boat"}, {"age": None}])
def test_bad_input_is_rejected(client, change):
    assert client.post("/api/predict", json={**GOOD, **change}).status_code == 400


def test_batch(client):
    csv = data.generate(10)[data.INPUTS].to_csv(index=False).encode()
    res = client.post("/api/batch", data={"file": (io.BytesIO(csv), "a.csv")})
    assert res.status_code == 200 and len(res.get_json()["rows"]) == 10
    for junk in (b"", b"a,b\n1,2\n"):
        assert client.post("/api/batch", data={"file": (io.BytesIO(junk), "a.csv")}).status_code == 400


def test_zero_interest_emi():
    assert float(data.emi(1200, 0, 12)) == 100
