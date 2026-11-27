"""Integration tests for FastAPI endpoints using TestClient."""
import io
import pytest
from fastapi.testclient import TestClient
from backend.main import app

client = TestClient(app)


def test_health():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "healthy"


def test_upload_valid_csv(tmp_path):
    # Create a small test CSV
    csv_content = "name,age,salary\nAlice,25,50000\nBob,32,75000\nCharlie,28,62000\n"
    files = {"file": ("test.csv", io.BytesIO(csv_content.encode()), "text/csv")}
    resp = client.post("/api/upload/", files=files)
    assert resp.status_code == 200
    data = resp.json()
    assert "session_id" in data
    assert data["rows"] == 3
    assert data["columns"] == 3


def test_upload_empty_file():
    files = {"file": ("empty.csv", io.BytesIO(b""), "text/csv")}
    resp = client.post("/api/upload/", files=files)
    assert resp.status_code in (400, 422)


def test_analysis_summary_not_found():
    resp = client.get("/api/analysis/nonexistent-session/summary")
    assert resp.status_code == 404


def test_upload_then_summary(tmp_path):
    csv_content = "product,price,qty\nApple,1.5,100\nBanana,0.8,200\nCherry,3.0,50\n"
    files = {"file": ("products.csv", io.BytesIO(csv_content.encode()), "text/csv")}
    upload_resp = client.post("/api/upload/", files=files)
    assert upload_resp.status_code == 200
    sid = upload_resp.json()["session_id"]

    summary_resp = client.get(f"/api/analysis/{sid}/summary")
    assert summary_resp.status_code == 200
    summary = summary_resp.json()
    assert "eda" in summary
    assert "quality" in summary
    assert "insights" in summary


def test_sample_endpoint(tmp_path):
    csv_content = "a,b,c\n1,2,3\n4,5,6\n7,8,9\n"
    files = {"file": ("test.csv", io.BytesIO(csv_content.encode()), "text/csv")}
    sid = client.post("/api/upload/", files=files).json()["session_id"]

    resp = client.get(f"/api/analysis/{sid}/sample?n=2")
    assert resp.status_code == 200
    assert len(resp.json()["rows"]) == 2
