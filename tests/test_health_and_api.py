from __future__ import annotations

from fastapi.testclient import TestClient
from backend.app.main import app


def test_health_and_session_lifecycle(tmp_path, monkeypatch):
    from backend.app import config

    monkeypatch.setattr(config.settings, "storage_dir", tmp_path)

    with TestClient(app) as client:
        res = client.get("/health")
        assert res.status_code == 200
        body = res.json()
        assert body["status"] == "ok"
        assert body["db"] == "connected"
        assert isinstance(body["gpu_available"], bool)
        assert isinstance(body["colmap_cuda"], bool)

        # List seeded jewelry assets
        assets_res = client.get("/api/v1/assets")
        assert assets_res.status_code == 200
        assert len(assets_res.json()) >= 2

        # Create synthetic scan session & run job synchronously
        s_res = client.post("/api/v1/sessions", json={"name": "Test Ear Scan", "source_type": "synthetic"})
        assert s_res.status_code == 201
        session_id = s_res.json()["id"]

        j_res = client.post(f"/api/v1/sessions/{session_id}/jobs", json={"run_sync": True})
        assert j_res.status_code == 201
        job = j_res.json()
        assert job["stage"] == "completed"
        assert job["progress_pct"] == 100

        # Verify anchors endpoint
        a_res = client.get(f"/api/v1/sessions/{session_id}/anchors")
        assert a_res.status_code == 200
        anchors = a_res.json()
        assert "left" in anchors["ears"]
        assert "lobe" in anchors["ears"]["left"]["targets"]
