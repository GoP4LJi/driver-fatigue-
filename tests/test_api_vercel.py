"""Automated tests for the Vercel-compatible FastAPI backend and browser frontend."""

import json
from pathlib import Path
import sys
import unittest

from fastapi import FastAPI
from fastapi.testclient import TestClient

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from api.index import app  # noqa: E402
from config.settings import DriverState, settings  # noqa: E402


def _build_sparse_open_landmarks() -> dict:
    """Return normalized sparse landmark map corresponding to open eyes, closed mouth, neutral pose."""
    pts = {
        # Left eye: (362, 385, 387, 263, 373, 380)
        "362": [0.55, 0.40, 0.0],
        "385": [0.57, 0.385, 0.0],
        "387": [0.59, 0.385, 0.0],
        "263": [0.61, 0.40, 0.0],
        "373": [0.59, 0.415, 0.0],
        "380": [0.57, 0.415, 0.0],
        # Right eye: (33, 160, 158, 133, 153, 144)
        "33": [0.39, 0.40, 0.0],
        "160": [0.41, 0.385, 0.0],
        "158": [0.43, 0.385, 0.0],
        "133": [0.45, 0.40, 0.0],
        "153": [0.43, 0.415, 0.0],
        "144": [0.41, 0.415, 0.0],
        # Mouth: (13, 14, 78, 308)
        "13": [0.50, 0.64, 0.0],
        "14": [0.50, 0.65, 0.0],
        "78": [0.45, 0.645, 0.0],
        "308": [0.55, 0.645, 0.0],
        # Head pose: (1, 199, 33, 263, 61, 291)
        "1": [0.50, 0.52, 0.0],
        "199": [0.50, 0.72, 0.0],
        "61": [0.44, 0.645, 0.0],
        "291": [0.56, 0.645, 0.0],
    }
    return pts


class TestVercelFastAPIBackend(unittest.TestCase):
    """Verify FastAPI entrypoint, endpoints, rule-only fallback, and config files."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.client = TestClient(app)

    def test_top_level_app_exported_and_no_server_camera(self) -> None:
        import ast

        self.assertIsInstance(app, FastAPI)
        api_source = (PROJECT_ROOT / "api" / "index.py").read_text(encoding="utf-8")
        tree = ast.parse(api_source)
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module == "detection.video_capture":
                self.fail("api/index.py must not import detection.video_capture")
            if isinstance(node, ast.Attribute) and node.attr == "VideoCapture":
                self.fail("api/index.py must not call cv2.VideoCapture")
            if isinstance(node, ast.Name) and node.id in ("VideoCamera", "VideoCapture"):
                self.fail(f"api/index.py must not reference {node.id}")

    def test_vercel_config_files_present_and_valid(self) -> None:
        vercel_cfg = json.loads((PROJECT_ROOT / "vercel.json").read_text(encoding="utf-8"))
        self.assertIn("rewrites", vercel_cfg)
        self.assertTrue(
            any(r.get("destination") == "/api/index.py" for r in vercel_cfg["rewrites"])
        )
        pyproject_text = (PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        self.assertIn('entrypoint = "api.index:app"', pyproject_text)
        self.assertTrue((PROJECT_ROOT / "main.py").exists())
        self.assertTrue((PROJECT_ROOT / "dashboard" / "app.py").exists())

    def test_health_endpoint(self) -> None:
        resp = self.client.get("/api/health")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["status"], "ok")
        self.assertFalse(data["server_camera"])
        self.assertIn(data["arbitration_mode"], ("rule_fallback", "hybrid"))
        self.assertEqual(data["components"]["feature_extractor"], "ready")
        self.assertEqual(data["components"]["hybrid_decision_engine"], "ready")

    def test_config_endpoint(self) -> None:
        resp = self.client.get("/api/config")
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertAlmostEqual(
            data["thresholds"]["ear_threshold"], settings.thresholds.ear_threshold
        )
        self.assertEqual(len(data["landmark_indices"]["left_eye"]), 6)

    def test_static_frontend_served(self) -> None:
        html_resp = self.client.get("/")
        self.assertEqual(html_resp.status_code, 200)
        self.assertIn("Real-Time Driver Fatigue", html_resp.text)

        css_resp = self.client.get("/styles.css")
        self.assertEqual(css_resp.status_code, 200)

        js_resp = self.client.get("/app.js")
        self.assertEqual(js_resp.status_code, 200)
        self.assertIn("/api/analyze/landmarks", js_resp.text)

    def test_analyze_sparse_landmarks_alert_and_rule_fallback(self) -> None:
        session_id = "test-sparse-alert"
        self.client.post("/api/session/reset", json={"session_id": session_id})

        resp = self.client.post(
            "/api/analyze/landmarks",
            json={
                "session_id": session_id,
                "frame_width": 640,
                "frame_height": 480,
                "face_detected": True,
                "landmarks_map": _build_sparse_open_landmarks(),
                "use_smoothing": False,
                "use_calibration": False,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertEqual(data["driver_state"], DriverState.ALERT.value)
        self.assertTrue(data["features"]["face_detected"])
        self.assertGreater(data["features"]["average_ear"], 0.25)
        if not data["ml_loaded"]:
            self.assertEqual(data["arbitration_method"], "rule_fallback")

    def test_analyze_full_landmark_array(self) -> None:
        sparse = _build_sparse_open_landmarks()
        full = [[0.0, 0.0, 0.0] for _ in range(478)]
        for k, val in sparse.items():
            full[int(k)] = val

        resp = self.client.post(
            "/api/analyze/landmarks",
            json={
                "session_id": "test-full-array",
                "frame_width": 640,
                "frame_height": 480,
                "face_detected": True,
                "landmarks": full,
                "use_smoothing": False,
                "use_calibration": False,
            },
        )
        self.assertEqual(resp.status_code, 200)
        self.assertTrue(resp.json()["features"]["face_detected"])

    def test_analyze_short_landmark_array_returns_422(self) -> None:
        resp = self.client.post(
            "/api/analyze/landmarks",
            json={
                "session_id": "test-short-array",
                "face_detected": True,
                "landmarks": [[0.1, 0.2, 0.0]] * 10,
            },
        )
        self.assertEqual(resp.status_code, 422)

    def test_analyze_missing_face_handled_gracefully(self) -> None:
        resp = self.client.post(
            "/api/analyze/landmarks",
            json={
                "session_id": "test-no-face",
                "face_detected": False,
                "landmarks_map": None,
            },
        )
        self.assertEqual(resp.status_code, 200)
        data = resp.json()
        self.assertFalse(data["features"]["face_detected"])
        self.assertFalse(data["features"]["valid"])

    def test_analyze_features_drowsy_and_distracted_with_counter_roundtrip(self) -> None:
        session_id = "test-features-seq"
        self.client.post("/api/session/reset", json={"session_id": session_id})

        counters = None
        last_data = None
        for i in range(6):
            resp = self.client.post(
                "/api/analyze/features",
                json={
                    "session_id": session_id,
                    "ear": 0.13,
                    "mar": 0.12,
                    "pitch": 0.0,
                    "yaw": 0.0,
                    "roll": 0.0,
                    "face_detected": True,
                    "timestamp": 1000.0 + i * 0.1,
                    "thresholds": {"ear_threshold": 0.21, "ear_consec_frames": 4},
                    "counters": counters,
                },
            )
            self.assertEqual(resp.status_code, 200)
            last_data = resp.json()
            counters = last_data["counters"]

        self.assertEqual(last_data["driver_state"], DriverState.DROWSY.value)
        self.assertGreaterEqual(last_data["rule_telemetry"]["closed_eyes_counter"], 4)

        # Reset and test head pose distraction
        self.client.post("/api/session/reset", json={"session_id": session_id})
        counters = None
        for i in range(6):
            resp = self.client.post(
                "/api/analyze/features",
                json={
                    "session_id": session_id,
                    "ear": 0.32,
                    "mar": 0.12,
                    "pitch": 0.0,
                    "yaw": 40.0,
                    "roll": 0.0,
                    "face_detected": True,
                    "timestamp": 2000.0 + i * 0.1,
                    "thresholds": {
                        "head_yaw_threshold": 25.0,
                        "distraction_consec_frames": 4,
                    },
                    "counters": counters,
                },
            )
            self.assertEqual(resp.status_code, 200)
            last_data = resp.json()
            counters = last_data["counters"]

        self.assertEqual(last_data["driver_state"], DriverState.DISTRACTED.value)
        self.assertGreaterEqual(last_data["rule_telemetry"]["distraction_counter"], 4)


if __name__ == "__main__":
    unittest.main()
