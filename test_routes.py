"""
test_routes.py — TC-01, TC-04, TC-05, TC-06, TC-07
Tests that do NOT require the trained model.
"""
import io
import os
import sys
import pytest

# Allow importing app from project root
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from app import app as flask_app


@pytest.fixture()
def client():
    flask_app.config["TESTING"] = True
    flask_app.config["WTF_CSRF_ENABLED"] = False
    with flask_app.test_client() as c:
        yield c


# TC-01: Home page loads
def test_home_page_loads(client):
    response = client.get("/")
    assert response.status_code == 200
    assert b"Pap Smear" in response.data


# TC-04: Submit without file
def test_submit_no_file(client):
    response = client.post("/predict", data={}, follow_redirects=True)
    assert response.status_code == 200
    assert b"No file selected" in response.data or b"error" in response.data.lower()


# TC-05: Unsupported file type
def test_unsupported_file_type(client):
    data = {"image": (io.BytesIO(b"fake content"), "test.txt")}
    response = client.post("/predict", data=data,
                           content_type="multipart/form-data", follow_redirects=True)
    assert response.status_code == 200
    assert b"Unsupported" in response.data or b"error" in response.data.lower()


# TC-07: Corrupted image
def test_corrupted_image(client):
    data = {"image": (io.BytesIO(b"not an image at all"), "corrupt.jpg")}
    response = client.post("/predict", data=data,
                           content_type="multipart/form-data", follow_redirects=True)
    assert response.status_code == 200
    # Should not crash — either validation error or runtime error page
    assert response.status_code in [200, 302]


# TC-12: About page loads
def test_about_page(client):
    response = client.get("/about")
    assert response.status_code == 200
    assert b"About" in response.data
