import pytest
import numpy as np
from app import app

@pytest.fixture
def client():
    app.testing = True
    with app.test_client() as client:
        yield client


def test_home_page(client):
    response = client.get("/")
    assert response.status_code == 200


def test_flower_prediction(client):
    data = {
        "sepal_length": 5.1,
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }

    response = client.post("/predict", data=data)

    assert response.status_code == 200


def test_prediction_invalid_input(client):
    data = {
        "sepal_length": "invalid",
        "sepal_width": 3.5,
        "petal_length": 1.4,
        "petal_width": 0.2
    }

    response = client.post("/predict", data=data)

    assert response.status_code in [400, 422]


def test_prediction_missing_input(client):
    data = {}

    response = client.post("/predict", data=data)

    assert response.status_code in [400, 422]