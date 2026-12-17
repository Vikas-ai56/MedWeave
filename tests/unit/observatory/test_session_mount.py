"""The Observatory serves the dashboard's read-only session API under /session."""

from fastapi.testclient import TestClient

from observatory.app import app


def test_session_health_is_served_under_session_prefix():
    response = TestClient(app).get("/session/api/health")
    assert response.status_code == 200
    assert response.json()["ok"] is True


def test_session_dashboard_without_database_reports_it_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("MEDWEAVE_DB", str(tmp_path / "absent.db"))
    from observatory.app import session_app

    snapshot = TestClient(session_app()).get("/api/dashboard").json()
    assert snapshot["database_exists"] is False
    assert snapshot["turns"] == []
