"""Unit tests for Phase 6 Streamlit Operator Dashboard (dashboard/app.py).

Verifies:
- State rendering and color-coded badge formatting (Alert, Drowsy, Distracted)
- Strict Unknown / Unavailable fallback and metric clearing on missing or invalid faces
- Never displaying stale feature values as current across consecutive frames
- Unmirrored inference vs. horizontally mirrored UI preview contract
- Single-camera ownership and clean resource lifecycle (no competing VideoCapture)
- Session duration, episode counters, and timestamped event history
- ML model metadata inspection and Rule-Only Fallback notice when no artifact exists
- Graceful degradation on camera errors, detector errors, disconnection, and missing audio
- Sidebar threshold and audio override propagation into core pipeline classes
"""

from contextlib import nullcontext
from pathlib import Path
import tempfile
import time
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import dashboard.app as dash
from config.settings import DriverState, settings
from detection.face_detection import FaceDetectionResult
from features.feature_extraction import DriverFeatures


class _FakeSlot:
    """Minimal Streamlit container/slot mock supporting context-manager usage."""

    def __init__(self) -> None:
        self.calls = []

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        return False

    def container(self):
        return self

    def empty(self):
        return _FakeSlot()

    def button(self, *args, **kwargs):
        return False

    def number_input(self, *args, **kwargs):
        return kwargs.get("value", 0)

    def selectbox(self, *args, **kwargs):
        options = kwargs.get("options", ["640x480"])
        return options[kwargs.get("index", 0)]

    def checkbox(self, *args, **kwargs):
        return kwargs.get("value", False)

    def toggle(self, *args, **kwargs):
        return kwargs.get("value", True)

    def slider(self, *args, **kwargs):
        return kwargs.get("value", 0.5)

    def columns(self, spec):
        count = spec if isinstance(spec, int) else len(spec)
        return [_FakeSlot() for _ in range(count)]

    def metric(self, *args, **kwargs):
        self.calls.append(("metric", args, kwargs))

    def markdown(self, *args, **kwargs):
        self.calls.append(("markdown", args, kwargs))

    def image(self, *args, **kwargs):
        self.calls.append(("image", args, kwargs))

    def caption(self, *args, **kwargs):
        self.calls.append(("caption", args, kwargs))

    def info(self, *args, **kwargs):
        self.calls.append(("info", args, kwargs))

    def warning(self, *args, **kwargs):
        self.calls.append(("warning", args, kwargs))

    def error(self, *args, **kwargs):
        self.calls.append(("error", args, kwargs))

    def success(self, *args, **kwargs):
        self.calls.append(("success", args, kwargs))

    def header(self, *args, **kwargs):
        pass

    def subheader(self, *args, **kwargs):
        pass

    def divider(self, *args, **kwargs):
        pass

    def line_chart(self, *args, **kwargs):
        self.calls.append(("line_chart", args, kwargs))

    def dataframe(self, *args, **kwargs):
        self.calls.append(("dataframe", args, kwargs))


def _make_mock_st(session_state=None):
    """Create a lightweight Streamlit module mock for unit testing UI functions."""
    mock_st = MagicMock()
    mock_st.session_state = session_state if session_state is not None else {}
    mock_st.sidebar = _FakeSlot()
    mock_st.empty.side_effect = lambda: _FakeSlot()
    created_columns = []

    def _columns(spec):
        count = spec if isinstance(spec, int) else len(spec)
        cols = [_FakeSlot() for _ in range(count)]
        created_columns.extend(cols)
        return cols

    mock_st.columns.side_effect = _columns
    mock_st._created_columns = created_columns
    return mock_st


class TestDashboardStateAndMetrics(unittest.TestCase):
    """Tests for frame evaluation, state rendering, and stale-metric prevention."""

    def test_valid_states_render_labels_and_metrics(self) -> None:
        """Valid DriverFeatures map cleanly to Alert, Drowsy, and Distracted display states."""
        cases = [
            (
                DriverState.ALERT,
                "Alert",
                DriverFeatures(
                    timestamp=1700000001.0,
                    left_ear=0.31,
                    right_ear=0.33,
                    average_ear=0.32,
                    mar=0.22,
                    pitch=1.2,
                    yaw=-2.4,
                    roll=0.5,
                    face_detected=True,
                    valid=True,
                ),
                {"hybrid_confidence": 0.92, "arbitration_method": "weighted_fusion"},
            ),
            (
                DriverState.DROWSY,
                "Drowsy",
                DriverFeatures(
                    timestamp=1700000002.0,
                    left_ear=0.14,
                    right_ear=0.16,
                    average_ear=0.15,
                    mar=0.25,
                    pitch=12.0,
                    yaw=0.0,
                    roll=1.0,
                    face_detected=True,
                    valid=True,
                ),
                {"hybrid_confidence": 0.88, "arbitration_method": "safety_override"},
            ),
            (
                DriverState.DISTRACTED,
                "Distracted",
                DriverFeatures(
                    timestamp=1700000003.0,
                    left_ear=0.30,
                    right_ear=0.30,
                    average_ear=0.30,
                    mar=0.20,
                    pitch=2.0,
                    yaw=31.5,
                    roll=-3.0,
                    face_detected=True,
                    valid=True,
                ),
                {"hybrid_confidence": 0.85, "arbitration_method": "safety_override"},
            ),
        ]

        for raw_state, expected_label, features, clf_meta in cases:
            ev = dash.evaluate_frame_result(
                features=features,
                clf_result=clf_meta,
                current_state=raw_state,
                fps=28.5,
                num_landmarks=478,
                audio_status="AUDIO: ON",
            )
            self.assertEqual(ev.display_state, expected_label)
            self.assertTrue(ev.metrics_available)
            self.assertEqual(ev.average_ear, features.average_ear)
            self.assertEqual(ev.mar, features.mar)
            self.assertEqual(ev.yaw, features.yaw)

            formatted = dash.sanitize_metrics_for_display(ev)
            self.assertEqual(formatted["state"], expected_label)
            self.assertEqual(formatted["face_status"], "Detected")
            self.assertEqual(formatted["average_ear"], f"{features.average_ear:.3f}")
            self.assertEqual(formatted["fps"], "28.5")

    def test_missing_or_invalid_face_forces_unknown_and_clears_metrics(self) -> None:
        """Whenever face_detected=False or valid=False, state is Unknown / Unavailable and metrics clear."""
        invalid_cases = [
            None,
            DriverFeatures(
                timestamp=1700000010.0,
                left_ear=0.32,
                right_ear=0.31,
                average_ear=0.315,
                mar=0.25,
                pitch=4.0,
                yaw=5.0,
                roll=1.0,
                face_detected=False,
                valid=False,
            ),
            DriverFeatures(
                timestamp=1700000011.0,
                left_ear=0.29,
                right_ear=0.30,
                average_ear=0.295,
                mar=0.21,
                pitch=3.0,
                yaw=-4.0,
                roll=0.5,
                face_detected=True,
                valid=False,
            ),
        ]

        for features in invalid_cases:
            ev = dash.evaluate_frame_result(
                features=features,
                clf_result={"hybrid_confidence": 0.99, "arbitration_method": "safety_override"},
                current_state=DriverState.DISTRACTED,
                fps=25.0,
            )
            self.assertEqual(ev.display_state, dash.DISPLAY_STATE_UNKNOWN)
            self.assertIsNone(ev.raw_state)
            self.assertFalse(ev.metrics_available)
            self.assertIsNone(ev.left_ear)
            self.assertIsNone(ev.right_ear)
            self.assertIsNone(ev.average_ear)
            self.assertIsNone(ev.mar)
            self.assertIsNone(ev.pitch)
            self.assertIsNone(ev.yaw)
            self.assertIsNone(ev.roll)
            self.assertIsNone(ev.confidence)
            self.assertIsNone(ev.risk_score)

            formatted = dash.sanitize_metrics_for_display(ev)
            self.assertEqual(formatted["state"], dash.DISPLAY_STATE_UNKNOWN)
            self.assertEqual(formatted["face_status"], "Missing")
            for k in ("confidence", "risk_score", "left_ear", "right_ear", "average_ear", "mar", "pitch", "yaw", "roll"):
                self.assertEqual(formatted[k], "--")

    def test_no_stale_metrics_retained_after_valid_frame(self) -> None:
        """Valid frame followed by missing-face frame must immediately purge stale metrics."""
        store = dash.init_session_state({})

        valid_ev = dash.evaluate_frame_result(
            features=DriverFeatures(
                timestamp=1700000020.0,
                left_ear=0.33,
                right_ear=0.33,
                average_ear=0.33,
                mar=0.18,
                pitch=1.0,
                yaw=2.0,
                roll=-1.0,
                face_detected=True,
                valid=True,
            ),
            clf_result={"hybrid_confidence": 0.95},
            current_state=DriverState.ALERT,
            fps=30.0,
        )
        dash.record_frame_in_session(valid_ev, state_store=store)
        self.assertEqual(store["latest_eval"].average_ear, 0.33)

        missing_ev = dash.evaluate_frame_result(
            features=DriverFeatures(timestamp=1700000021.0, face_detected=False, valid=False),
            clf_result={"hybrid_confidence": 0.95},
            current_state=DriverState.ALERT,
            fps=30.0,
        )
        dash.record_frame_in_session(missing_ev, state_store=store)

        self.assertEqual(store["latest_eval"].display_state, dash.DISPLAY_STATE_UNKNOWN)
        self.assertIsNone(store["latest_eval"].average_ear)
        latest_chart_row = store["telemetry_history"][-1]
        self.assertTrue(np.isnan(latest_chart_row["average_ear"]))
        self.assertTrue(np.isnan(latest_chart_row["mar"]))
        self.assertTrue(np.isnan(latest_chart_row["pitch"]))

    def test_render_panels_output_unknown_badge_when_invalid(self) -> None:
        """render_live_panel and render_metrics_panel render Unknown / Unavailable badge and '--' metrics."""
        mock_st = _make_mock_st()
        slot_video = _FakeSlot()
        slot_status = _FakeSlot()
        slot_metrics = _FakeSlot()
        slot_charts = _FakeSlot()

        invalid_ev = dash.evaluate_frame_result(
            features=DriverFeatures(timestamp=1700000030.0, face_detected=False, valid=False),
            clf_result=None,
            current_state=None,
            fps=15.0,
        )

        with patch.object(dash, "st", mock_st):
            dash.render_live_panel(
                invalid_ev,
                is_running=True,
                video_container=slot_video,
                status_container=slot_status,
            )
            dash.render_metrics_panel(
                invalid_ev,
                telemetry_history=None,
                metrics_container=slot_metrics,
                charts_container=slot_charts,
            )

        markdown_texts = [call.args[0] for call in mock_st.markdown.call_args_list]
        self.assertTrue(any(dash.DISPLAY_STATE_UNKNOWN in txt for txt in markdown_texts))
        metric_calls = [
            call_args
            for col in mock_st._created_columns
            for kind, call_args, _ in col.calls
            if kind == "metric"
        ]
        metric_map = {label: val for label, val in metric_calls}
        self.assertEqual(metric_map["Face Status"], "Missing")
        self.assertEqual(metric_map["Confidence"], "--")
        self.assertEqual(metric_map["EAR (Average)"], "--")
        self.assertEqual(metric_map["MAR (Mouth)"], "--")
        self.assertEqual(metric_map["Head Pitch"], "--")
        self.assertEqual(mock_st.warning.call_count, 1)


class TestDashboardSessionAndEpisodes(unittest.TestCase):
    """Tests for session duration, episode counters, and timestamped alert log."""

    def test_episode_counting_and_event_log(self) -> None:
        """Consecutive hazardous frames count as one episode; transitions increment and log."""
        store = dash.init_session_state({})

        def _make_ev(ts: float, state: DriverState, valid: bool = True):
            feats = DriverFeatures(
                timestamp=ts,
                left_ear=0.18 if state == DriverState.DROWSY else 0.30,
                right_ear=0.18 if state == DriverState.DROWSY else 0.30,
                average_ear=0.18 if state == DriverState.DROWSY else 0.30,
                mar=0.22,
                pitch=0.0,
                yaw=30.0 if state == DriverState.DISTRACTED else 0.0,
                roll=0.0,
                face_detected=valid,
                valid=valid,
            )
            return dash.evaluate_frame_result(
                features=feats,
                clf_result={
                    "hybrid_confidence": 0.90,
                    "rule_telemetry": {"trigger_reason": f"Test {state.value}"},
                },
                current_state=state,
                fps=30.0,
            )

        # Frame 1: Alert
        dash.record_frame_in_session(_make_ev(1700000100.0, DriverState.ALERT), state_store=store)
        # Frames 2-3: Sustained Drowsy -> should count as 1 episode
        dash.record_frame_in_session(_make_ev(1700000101.0, DriverState.DROWSY), state_store=store)
        dash.record_frame_in_session(_make_ev(1700000102.0, DriverState.DROWSY), state_store=store)
        # Frame 4: Invalid/missing -> Unknown (no episode increment)
        dash.record_frame_in_session(_make_ev(1700000103.0, DriverState.DISTRACTED, valid=False), state_store=store)
        # Frame 5-6: Distracted -> counts as 1 episode
        dash.record_frame_in_session(_make_ev(1700000104.0, DriverState.DISTRACTED), state_store=store)
        dash.record_frame_in_session(_make_ev(1700000105.0, DriverState.DISTRACTED), state_store=store)
        # Frame 7: Alert then Frame 8: Drowsy -> 2nd Drowsy episode
        dash.record_frame_in_session(_make_ev(1700000106.0, DriverState.ALERT), state_store=store)
        dash.record_frame_in_session(_make_ev(1700000107.0, DriverState.DROWSY), state_store=store)

        self.assertEqual(store["drowsy_episodes"], 2)
        self.assertEqual(store["distracted_episodes"], 1)
        self.assertEqual(len(store["event_history"]), 3)
        self.assertEqual(store["event_history"][0]["State"], "Drowsy")
        self.assertEqual(store["event_history"][1]["State"], "Distracted")

        dash.reset_session_metrics(store)
        self.assertEqual(store["drowsy_episodes"], 0)
        self.assertEqual(store["distracted_episodes"], 0)
        self.assertEqual(store["event_history"], [])
        self.assertEqual(len(store["telemetry_history"]), 0)

    def test_duration_formatting(self) -> None:
        """Session duration accumulates cleanly and formats as HH:MM:SS."""
        store = dash.init_session_state({})
        store["is_running"] = True
        store["session_start_time"] = 1000.0
        store["accumulated_duration_sec"] = 65.0
        dur = dash.get_session_duration_seconds(store, now=1060.0)
        self.assertAlmostEqual(dur, 125.0)
        self.assertEqual(dash.format_duration(dur), "00:02:05")


class TestDashboardPipelineAndErrorHandling(unittest.TestCase):
    """Tests for single-camera ownership, unmirrored inference, model fallback, and errors."""

    def test_model_metadata_rule_only_fallback_when_empty(self) -> None:
        """Missing .joblib artifact reports Rule-Only Fallback with clear notice."""
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            predictor = MagicMock()
            predictor.is_loaded.return_value = False
            meta = dash.inspect_model_metadata(
                model_path=tmp_dir / "driver_state_classifier.joblib",
                predictor=predictor,
                saved_models_dir=tmp_dir,
            )
            self.assertFalse(meta["loaded"])
            self.assertEqual(meta["mode"], "Rule-Only Fallback")
            self.assertIn("Rule-Only Fallback", meta["notice"])

    def test_model_metadata_when_loaded(self) -> None:
        """Loaded predictor reports Hybrid (ML + Rules) and estimator type."""
        predictor = MagicMock()
        predictor.is_loaded.return_value = True
        predictor._model = MagicMock()
        type(predictor._model).__name__ = "RandomForestClassifier"
        predictor.feature_columns = ["ear", "mar", "pitch", "yaw", "roll"]

        meta = dash.inspect_model_metadata(
            model_path=Path("nonexistent.joblib"),
            predictor=predictor,
            saved_models_dir=Path("."),
        )
        self.assertTrue(meta["loaded"])
        self.assertEqual(meta["mode"], "Hybrid (ML + Rules)")
        self.assertEqual(meta["model_type"], "RandomForestClassifier")

    def test_unmirrored_inference_mirrored_preview_and_single_camera(self) -> None:
        """Inference uses original unmirrored frame while UI receives mirrored RGB frame."""
        # Construct asymmetric frame: left half blue-ish (10), right half bright (200)
        raw_frame = np.zeros((48, 64, 3), dtype=np.uint8)
        raw_frame[:, :32, :] = 10
        raw_frame[:, 32:, :] = 200

        mock_cam = MagicMock()
        mock_cam.camera_index = 0
        mock_cam.width = 640
        mock_cam.height = 480
        mock_cam.fps = 30
        mock_cam.is_opened.return_value = True
        mock_cam.read_frame.return_value = (True, raw_frame)
        mock_cam.get_fps.return_value = 29.8
        mock_cam.mirror_frame.side_effect = lambda f: f[:, ::-1, :].copy()

        mock_detector = MagicMock()
        fake_landmarks = [MagicMock(x=0.5, y=0.5, z=0.0) for _ in range(478)]
        mock_detector.detect_landmarks.return_value = FaceDetectionResult(
            has_face=True,
            landmarks=fake_landmarks,
            timestamp_ms=100,
        )
        mock_detector.get_landmark_points_2d.return_value = np.array([[32, 24]], dtype=np.int32)

        mock_extractor = MagicMock()
        mock_extractor.extract_features.return_value = DriverFeatures(
            timestamp=1700000200.0,
            left_ear=0.31,
            right_ear=0.30,
            average_ear=0.305,
            mar=0.20,
            pitch=1.0,
            yaw=2.0,
            roll=0.0,
            face_detected=True,
            valid=True,
        )

        mock_hybrid = MagicMock()
        mock_hybrid.rule_engine = MagicMock()
        mock_hybrid.ml_predictor = MagicMock()
        mock_hybrid.ml_predictor.is_loaded.return_value = False
        mock_hybrid.decide.return_value = (
            DriverState.ALERT,
            {
                "hybrid_confidence": 0.94,
                "arbitration_method": "rule_fallback",
                "ml_loaded": False,
                "ml_state": None,
                "rule_state": DriverState.ALERT,
                "rule_telemetry": {"trigger_reason": "Driver attentive and alert."},
            },
        )

        mock_alert = MagicMock()
        mock_alert.initialize.return_value = False
        mock_alert.unavailable_reason = "No audio device"
        mock_alert.get_status_label.return_value = "AUDIO: UNAVAILABLE"

        mock_vis = MagicMock()
        mock_vis.draw_landmarks.side_effect = lambda img, *a, **kw: img
        mock_vis.draw_head_pose_axes.side_effect = lambda img, *a, **kw: img

        cam_factory = MagicMock(return_value=mock_cam)
        det_factory = MagicMock(return_value=mock_detector)

        pipeline = dash.DashboardPipeline(
            camera_factory=cam_factory,
            detector_factory=det_factory,
            feature_extractor=mock_extractor,
            hybrid_classifier=mock_hybrid,
            alert_manager=mock_alert,
            visualizer=mock_vis,
        )

        store = dash.init_session_state({})
        self.assertTrue(dash.start_monitoring_session(pipeline, state_store=store))
        # Calling start again with same config reuses single open camera (no 2nd VideoCapture!)
        self.assertTrue(pipeline.start())
        cam_factory.assert_called_once()

        ok, evaluation = pipeline.process_next_frame(draw_mesh=False, draw_pose_axes=True)
        self.assertTrue(ok)
        self.assertEqual(evaluation.display_state, "Alert")
        self.assertTrue(evaluation.metrics_available)

        # Verify FaceDetector received the UNMIRRORED raw_frame (left side == 10, right side == 200)
        passed_frame = mock_detector.detect_landmarks.call_args[0][0]
        self.assertEqual(int(passed_frame[0, 0, 0]), 10)
        self.assertEqual(int(passed_frame[0, -1, 0]), 200)

        # Verify UI preview received the MIRRORED frame (left side == 200, right side == 10)
        self.assertIsNotNone(evaluation.annotated_frame_rgb)
        self.assertEqual(int(evaluation.annotated_frame_rgb[0, 0, 0]), 200)
        self.assertEqual(int(evaluation.annotated_frame_rgb[0, -1, 0]), 10)

        # Audio alert triggered & audio unavailability was non-fatal
        mock_alert.trigger_alert.assert_called_once_with(DriverState.ALERT)
        self.assertEqual(pipeline.last_audio_warning, "No audio device")

        dash.stop_monitoring_session(pipeline, state_store=store)
        mock_cam.release.assert_called()
        mock_detector.close.assert_called()
        mock_alert.close.assert_called()
        self.assertEqual(store["latest_eval"].display_state, dash.DISPLAY_STATE_UNKNOWN)

    def test_camera_start_failure_degrades_gracefully(self) -> None:
        """Camera open/permission RuntimeError is caught cleanly without crashing."""
        failing_cam = MagicMock()
        failing_cam.start.side_effect = RuntimeError("Camera permission denied")
        failing_cam.is_opened.return_value = False

        mock_alert = MagicMock()
        mock_alert.initialize.return_value = True
        mock_alert.get_status_label.return_value = "AUDIO: ON"

        pipeline = dash.DashboardPipeline(
            camera_factory=MagicMock(return_value=failing_cam),
            detector_factory=MagicMock(),
            alert_manager=mock_alert,
        )
        store = dash.init_session_state({})
        started = dash.start_monitoring_session(pipeline, state_store=store)

        self.assertFalse(started)
        self.assertFalse(store["is_running"])
        self.assertIn("Camera permission denied", store["camera_error"])
        mock_alert.close.assert_called()

    def test_detector_failure_releases_camera_cleanly(self) -> None:
        """If FaceDetector initialization fails, already-opened VideoCamera is released."""
        mock_cam = MagicMock()
        mock_cam.is_opened.return_value = True

        failing_det = MagicMock()
        failing_det.initialize.side_effect = FileNotFoundError("face_landmarker.task missing")

        pipeline = dash.DashboardPipeline(
            camera_factory=MagicMock(return_value=mock_cam),
            detector_factory=MagicMock(return_value=failing_det),
            alert_manager=MagicMock(),
        )
        store = dash.init_session_state({})
        started = dash.start_monitoring_session(pipeline, state_store=store)

        self.assertFalse(started)
        self.assertIn("face_landmarker.task missing", store["camera_error"])
        mock_cam.release.assert_called()

    def test_runtime_settings_propagate_to_rules_hybrid_and_audio(self) -> None:
        """Sidebar overrides update TemporalRuleEngine, HybridDecisionEngine, and AlertManager."""
        mock_alert = MagicMock()
        mock_alert.get_status_label.return_value = "AUDIO: MUTED"

        pipeline = dash.DashboardPipeline(alert_manager=mock_alert)
        pipeline.update_runtime_settings(
            {
                "ear_threshold": 0.21,
                "ear_consec_frames": 12,
                "mar_threshold": 0.68,
                "mar_consec_frames": 10,
                "head_pitch_threshold": 18.0,
                "head_yaw_threshold": 25.0,
                "head_roll_threshold": 22.0,
                "distraction_consec_frames": 18,
                "ml_weight": 0.75,
                "rule_weight": 0.25,
                "enable_audio": False,
                "alert_volume": 0.35,
                "alert_cooldown": 5.0,
            }
        )

        self.assertAlmostEqual(pipeline.rule_engine.ear_threshold, 0.21)
        self.assertEqual(pipeline.rule_engine.ear_consec_frames, 12)
        self.assertAlmostEqual(pipeline.rule_engine.mar_threshold, 0.68)
        self.assertAlmostEqual(pipeline.hybrid_classifier.ml_weight, 0.75)
        self.assertAlmostEqual(pipeline.hybrid_classifier.rule_weight, 0.25)
        mock_alert.set_volume.assert_called_with(0.35)
        mock_alert.set_enabled.assert_called_with(False)
        self.assertEqual(mock_alert.cooldown, 5.0)

    def test_main_handles_camera_disconnect_mid_stream(self) -> None:
        """main() stops cleanly and surfaces error if camera disconnects mid-stream."""
        mock_pipeline = MagicMock()
        mock_pipeline.ml_predictor = MagicMock()
        mock_pipeline.ml_predictor.is_loaded.return_value = False
        mock_pipeline.alert_manager = MagicMock()
        mock_pipeline.alert_manager.get_status_label.return_value = "AUDIO: UNAVAILABLE"
        mock_pipeline.last_audio_warning = None
        mock_pipeline.process_next_frame.return_value = (
            False,
            dash.evaluate_frame_result(features=None, clf_result=None, current_state=None, fps=0.0),
        )

        session_state = dash.init_session_state({"is_running": True, "pipeline": mock_pipeline})
        mock_st = _make_mock_st(session_state=session_state)

        with patch.object(dash, "st", mock_st), patch("dashboard.app.time.sleep", return_value=None):
            dash.main()

        self.assertFalse(session_state["is_running"])
        self.assertIn("disconnected", session_state["camera_error"].lower())
        mock_pipeline.stop.assert_called()
        mock_st.error.assert_called()


if __name__ == "__main__":
    unittest.main()
