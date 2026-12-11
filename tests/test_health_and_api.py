from __future__ import annotations

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image
from fastapi.testclient import TestClient
import trimesh
from backend.app.main import app


def test_consent_required_and_user_upload_queues_reconstruction(tmp_path, monkeypatch):
    from backend.app import config
    from backend.app.api import sessions as sessions_api

    monkeypatch.setattr(config.settings, "storage_dir", tmp_path)
    monkeypatch.setattr(sessions_api, "run_job_in_background", lambda *_args: None)
    image_buffer = BytesIO()
    Image.new("RGB", (64, 64), color=(150, 100, 90)).save(image_buffer, format="PNG")
    image_bytes = image_buffer.getvalue()

    with TestClient(app) as client:
        rejected = client.post(
            "/api/v1/sessions/upload",
            data={"consent": "false"},
            files={"file": ("portrait.png", image_bytes, "image/png")},
        )
        assert rejected.status_code == 400
        assert list((tmp_path / "samples").glob("**/*")) == []

        monkeypatch.setattr(sessions_api, "MAX_UPLOAD_BYTES", 2)
        too_large = client.post(
            "/api/v1/sessions/upload",
            data={"consent": "true"},
            files={"file": ("portrait.png", image_bytes, "image/png")},
        )
        assert too_large.status_code == 413
        assert list((tmp_path / "samples").glob("**/*")) == []

        monkeypatch.setattr(sessions_api, "MAX_UPLOAD_BYTES", 250 * 1024 * 1024)
        uploaded = client.post(
            "/api/v1/sessions/upload",
            data={"consent": "true", "name": "My Portrait"},
            files={"file": ("portrait.png", image_bytes, "image/png")},
        )
        assert uploaded.status_code == 201
        body = uploaded.json()
        assert body["session"]["name"] == "My Portrait"
        assert body["session"]["source_type"] == "images"
        assert body["job"]["stage"] == "queued"

        stored_path = Path(body["session"]["input_path"])
        assert stored_path.is_file()
        assert stored_path.parent == tmp_path / "samples" / body["session"]["id"]
        assert stored_path.read_bytes() == image_bytes
        assert client.get(
            f"/storage/samples/{body['session']['id']}/{stored_path.name}"
        ).status_code == 404

        guided = client.post(
            "/api/v1/sessions/upload",
            data={
                "consent": "true",
                "view_names": ["front", "left_45", "right_45"],
            },
            files=[
                ("files", ("front.png", image_bytes, "image/png")),
                ("files", ("left.png", image_bytes, "image/png")),
                ("files", ("right.png", image_bytes, "image/png")),
            ],
        )
        assert guided.status_code == 201
        guided_input = Path(guided.json()["session"]["input_path"])
        manifest = (guided_input / "view_manifest.json").read_text(encoding="utf-8")
        assert '"capture_mode": "guided_multi_view"' in manifest
        assert {path.stem for path in guided_input.glob("*.png")} == {
            "front",
            "left_45",
            "right_45",
        }

        full_names = [
            "front",
            "left_45",
            "right_45",
            "left_profile",
            "right_profile",
            "left_ear_closeup",
            "right_ear_closeup",
            "nose_closeup",
            "neck_upper_chest",
        ]
        full = client.post(
            "/api/v1/sessions/upload",
            data={
                "consent": "true",
                "view_names": full_names,
            },
            files=[
                ("files", (f"{name}.png", image_bytes, "image/png"))
                for name in full_names
            ],
        )
        assert full.status_code == 201
        full_input = Path(full.json()["session"]["input_path"])
        full_manifest = (full_input / "view_manifest.json").read_text(encoding="utf-8")
        assert '"capture_profile": "full_nine_view"' in full_manifest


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
        assets = assets_res.json()
        expected_assets = {
            "Royal Jhumka": ("royal_jhumka.glb", "lobe"),
            "Solitaire Halo Stud": ("solitaire_halo_stud.glb", "lobe"),
            "Classic Huggie Hoop": ("classic_huggie_hoop.glb", "lobe"),
            "Sculpted Helix Cuff": ("sculpted_helix_cuff.glb", "helix"),
            "Diamond Nose Pin": ("diamond_nose_pin.glb", "nose_pin_left"),
            "Gold Nath Ring": ("gold_nath_ring.glb", "nose_septum"),
            "Gold Cuban Chain": ("gold_cuban_chain.glb", "neck_chain_curve"),
            "Pendant Necklace": ("pendant_necklace.glb", "neck_chain_curve"),
        }
        returned_assets = {asset["name"]: asset for asset in assets}
        assert expected_assets.keys() <= returned_assets.keys()
        for name, (filename, target) in expected_assets.items():
            asset = returned_assets[name]
            assert asset["anchor_target"] == target
            assert asset["glb_url"] == f"/storage/assets/{filename}"
        for asset in assets:
            model_res = client.get(asset["glb_url"])
            assert model_res.status_code == 200
            assert model_res.content[:4] == b"glTF"
        assert client.get("/api/v1/assets/not-an-asset/model.glb").status_code == 404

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

        appearance_res = client.get(f"/api/v1/sessions/{session_id}/appearance")
        assert appearance_res.status_code == 200
        appearance = appearance_res.json()
        assert appearance["face_type"] in {"oval", "round", "square", "heart", "oblong"}
        assert len(appearance["skin_rgb"]) == 3
        assert appearance["hair_length"] in {"short", "long"}

        avatar_path = tmp_path / "runs" / session_id / "reconstructed.glb"
        avatar = trimesh.load(avatar_path, force="scene")
        assert {"head_skin", "eyeballs", "irises", "pupils", "hair_mesh"} <= set(avatar.geometry)
        assert "mediapipe_face" not in avatar.geometry
        run_dir = tmp_path / "runs" / session_id
        assert (run_dir / "face_texture.png").is_file()
        assert (run_dir / "landmarks.json").is_file()
        assert (run_dir / "anchors.json").is_file()
        assert (run_dir / "quality_report.json").is_file()
        avatars_res = client.get("/api/v1/avatars")
        assert avatars_res.status_code == 200
        assert any(item["session_id"] == session_id for item in avatars_res.json())

        hairstyle_res = client.post(
            f"/api/v1/sessions/{session_id}/hairstyle",
            json={"hairstyle": "long"},
        )
        assert hairstyle_res.status_code == 200
        assert hairstyle_res.json()["hairstyle_selection"] == "long"
        assert hairstyle_res.json()["applied_hair_length"] == "long"
        updated_avatar = trimesh.load(avatar_path, force="scene")
        assert len(updated_avatar.geometry["hair_mesh"].faces) > len(avatar.geometry["hair_mesh"].faces)

        manual_position = [-72.1, -40.0, -74.0]
        manual_res = client.post(
            f"/api/v1/sessions/{session_id}/anchors",
            json={"left": {"lobe_tip": {"position_xyz": manual_position}}},
        )
        assert manual_res.status_code == 200
        solved_position = np.asarray(
            manual_res.json()["ears"]["left"]["targets"]["lobe"]["position_xyz"]
        )
        head = avatar.geometry["head_skin"]
        assert np.linalg.norm(head.vertices - solved_position, axis=1).min() < 1.0
