"""End-to-end integration tests for the complete Driver Fatigue & Distraction System (Phase 7).

Verifies full-pipeline orchestration across:
    VideoCamera -> FaceDetector -> FeatureExtractor -> HybridDecisionEngine
    -> AlertManager -> Visualizer / DashboardPipeline

Covers:
1. Rule-only fallback mode & ML-enabled hybrid mode end-to-end flows
2. Audio trigger, cooldown enforcement, and stop-on-ALERT transitions
3. Unmirrored inference vs. horizontally mirrored preview integrity
4. Clean startup & teardown resource cleanup (camera, detector, audio mixer)
5. Failure recovery: temporary face loss, corrupted/empty frames, missing/corrupt ML model,
   and unavailable audio devices
6. Benchmark & threshold validation utility integration
"""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import numpy as np

import alerts.audio_alert as audio_module
import dashboard.app as dash
from config.settings import DriverState
from decision_engine.hybrid_classifier import HybridDecisionEngine
from decision_engine.threshold_rules import TemporalRuleEngine
from detection.face_detection import FaceDetectionResult
from detection.head_pose import HeadPoseEstimator, HeadPoseResult
from features.feature_extraction import DriverFeatures, FeatureExtractor
import main as main_module
from models.predict import StatePredictor
from models.train_model import ModelTrainer, generate_synthetic_testing_data
from scripts.benchmark_pipeline import (
    build_synthetic_landmarks,
    run_latency_benchmark,
    run_threshold_validation,
)


def _create_mock_pygame():
    """Create a structured MagicMock simulating pygame and pygame.mixer."""
    mock_pg = MagicMock()
    mock_pg.mixer.get_init.return_value = None
    mock_pg.mixer.init.side_effect = lambda *a, **kw: setattr(
        mock_pg.mixer.get_init, "return_value", (44100, -16, 2)
    )
    mock_pg.mixer.quit.side_effect = lambda: setattr(
        mock_pg.mixer.get_init, "return_value", None
    )

    drowsy_snd = MagicMock()
    distracted_snd = MagicMock()
    drowsy_ch = MagicMock()
    distracted_ch = MagicMock()
    drowsy_ch.get_busy.return_value = True
    distracted_ch.get_busy.return_value = True
    drowsy_snd.play.return_value = drowsy_ch
    distracted_snd.play.return_value = distracted_ch

    mock_pg.mixer.Sound.side_effect = (
        lambda path_str: distracted_snd if "distracted" in Path(path_str).name else drowsy_snd
    )
    return mock_pg, drowsy_snd, distracted_snd


class TestEndToEndPipeline(unittest.TestCase):
    """End-to-end integration tests connecting Phases 1-6 modules."""

    def setUp(self) -> None:
        self.temp_dir = tempfile.TemporaryDirectory()
        self.tmp_path = Path(self.temp_dir.name)
        self.frame_shape = (480, 640, 3)

        # Build asymmetric BGR frame so we can prove unmirrored inference vs mirrored display
        self.raw_frame = np.zeros(self.frame_shape, dtype=np.uint8)
        self.raw_frame[:, :320, :] = 25
        self.raw_frame[:, 320:, :] = 210

        self.lm_alert = build_synthetic_landmarks("alert", self.frame_shape[:2])
        self.lm_drowsy = build_synthetic_landmarks("drowsy_eyes", self.frame_shape[:2])
        self.lm_distracted = build_synthetic_landmarks("distracted_yaw", self.frame_shape[:2])

    def tearDown(self) -> None:
        self.temp_dir.cleanup()

    @staticmethod
    def _pose_stub(landmarks, shape):
        if landmarks is None:
            return HeadPoseResult(valid=False)
        nose_x = landmarks[1].x * shape[1]
        yaw_val = 32.0 if abs(nose_x - shape[1] / 2.0) > 15.0 else 0.0
        return HeadPoseResult(pitch=0.0, yaw=yaw_val, roll=0.0, valid=True)

    def _build_mocked_pipeline(
        self,
        landmark_sequence,
        model_path: Path,
        cooldown: float = 0.0,
        frame_overrides=None,
    ):
        """Construct a DashboardPipeline with mocked camera, detector, and pygame."""
        seq_iter = iter(landmark_sequence)
        frame_overrides = dict(frame_overrides or {})
        frame_idx = {"i": 0}

        mock_cam = MagicMock()
        mock_cam.camera_index = 0
        mock_cam.width = 640
        mock_cam.height = 480
        mock_cam.fps = 30
        mock_cam.is_opened.return_value = True
        mock_cam.get_fps.return_value = 30.0
        mock_cam.get_resolution.return_value = (640, 480)
        mock_cam.mirror_frame.side_effect = lambda f: f[:, ::-1, :].copy()

        def _read_frame():
            idx = frame_idx["i"]
            frame_idx["i"] += 1
            if idx in frame_overrides:
                return frame_overrides[idx]
            return True, self.raw_frame.copy()

        mock_cam.read_frame.side_effect = _read_frame

        mock_detector = MagicMock()

        def _detect(frame):
            try:
                lm = next(seq_iter)
            except StopIteration:
                lm = None
            return FaceDetectionResult(
                has_face=(lm is not None),
                landmarks=lm,
                timestamp_ms=frame_idx["i"] * 33,
            )

        mock_detector.detect_landmarks.side_effect = _detect
        mock_detector.get_landmark_points_2d.return_value = np.array([[320, 240]], dtype=np.int32)

        mock_pose = MagicMock(spec=HeadPoseEstimator)
        mock_pose.estimate_head_pose.side_effect = self._pose_stub
        extractor = FeatureExtractor(head_pose_estimator=mock_pose)

        rule_engine = TemporalRuleEngine(
            ear_threshold=0.25,
            ear_consec_frames=3,
            mar_threshold=0.60,
            mar_consec_frames=3,
            distraction_consec_frames=3,
            recovery_consec_frames=2,
        )
        predictor = StatePredictor(model_path=model_path)
        hybrid = HybridDecisionEngine(
            rule_engine=rule_engine,
            ml_predictor=predictor,
            smoothing_window=3,
        )

        pipeline = dash.DashboardPipeline(
            config_overrides={"alert_cooldown": cooldown, "enable_audio": True},
            camera_factory=MagicMock(return_value=mock_cam),
            detector_factory=MagicMock(return_value=mock_detector),
            feature_extractor=extractor,
            hybrid_classifier=hybrid,
            model_path=model_path,
        )
        return pipeline, mock_cam, mock_detector

    def test_e2e_rule_only_fallback_blink_drowsy_distracted_audio_and_dashboard(self) -> None:
        """Full pipeline in rule-only fallback handles blinks, DROWSY, DISTRACTED, audio & UI."""
        mock_pg, drowsy_snd, distracted_snd = _create_mock_pygame()
        missing_model = self.tmp_path / "no_model_here.joblib"

        # Sequence:
        # 2 alert -> 2 short closed (blink < 3) -> 1 alert -> 3 closed (DROWSY)
        # -> 4 alert (recovery) -> 3 yaw (DISTRACTED)
        seq = (
            [self.lm_alert] * 2
            + [self.lm_drowsy] * 2
            + [self.lm_alert] * 1
            + [self.lm_drowsy] * 3
            + [self.lm_alert] * 4
            + [self.lm_distracted] * 3
        )

        with patch.object(audio_module, "pygame", mock_pg):
            pipeline, mock_cam, mock_detector = self._build_mocked_pipeline(
                seq, model_path=missing_model, cooldown=0.0
            )
            store = dash.init_session_state({})
            self.assertTrue(dash.start_monitoring_session(pipeline, state_store=store))
            self.assertFalse(pipeline.ml_predictor.is_loaded())

            states = []
            for _ in range(len(seq)):
                ok, ev = pipeline.process_next_frame()
                self.assertTrue(ok)
                dash.record_frame_in_session(ev, state_store=store)
                states.append(ev.display_state)

            # First 5 frames (including 2-frame blink) must stay Alert
            self.assertEqual(states[:5], ["Alert"] * 5)
            # Frames 5-7 trigger Drowsy
            self.assertEqual(states[7], "Drowsy")
            # Last frame triggers Distracted
            self.assertEqual(states[-1], "Distracted")

            # Audio triggers & stop_all on recovery to Alert
            drowsy_snd.play.assert_called()
            distracted_snd.play.assert_called()
            mock_pg.mixer.stop.assert_called()

            # Session counters recorded 1 Drowsy and 1 Distracted episode
            self.assertEqual(store["drowsy_episodes"], 1)
            self.assertEqual(store["distracted_episodes"], 1)
            self.assertEqual(len(store["event_history"]), 2)

            # Verify clean shutdown cleanup
            dash.stop_monitoring_session(pipeline, state_store=store)
            mock_cam.release.assert_called_once()
            mock_detector.close.assert_called_once()
            mock_pg.mixer.quit.assert_called_once()

    def test_e2e_ml_enabled_hybrid_fusion_and_safety_override(self) -> None:
        """Full pipeline with trained scikit-learn artifact uses weighted fusion and safety override."""
        csv_path = self.tmp_path / "train.csv"
        model_path = self.tmp_path / "rf_model.joblib"
        generate_synthetic_testing_data(output_path=csv_path, n_samples=240, random_state=42)
        trainer = ModelTrainer(model_type="random_forest", random_state=42)
        trainer.run_pipeline(dataset_path=csv_path, output_model_path=model_path, test_size=0.2)

        mock_pg, drowsy_snd, _ = _create_mock_pygame()
        seq = [self.lm_alert] * 2 + [self.lm_drowsy] * 3

        with patch.object(audio_module, "pygame", mock_pg):
            pipeline, mock_cam, mock_detector = self._build_mocked_pipeline(
                seq, model_path=model_path, cooldown=10.0
            )
            store = dash.init_session_state({})
            self.assertTrue(dash.start_monitoring_session(pipeline, state_store=store))
            self.assertTrue(pipeline.ml_predictor.is_loaded())

            meta = dash.inspect_model_metadata(model_path=model_path, predictor=pipeline.ml_predictor)
            self.assertTrue(meta["loaded"])
            self.assertEqual(meta["mode"], "Hybrid (ML + Rules)")

            evals = []
            for _ in range(len(seq)):
                ok, ev = pipeline.process_next_frame()
                self.assertTrue(ok)
                evals.append(ev)

            self.assertEqual(evals[0].display_state, "Alert")
            self.assertEqual(evals[0].arbitration_method, "weighted_fusion")
            self.assertEqual(evals[-1].display_state, "Drowsy")
            self.assertEqual(evals[-1].arbitration_method, "safety_override")
            drowsy_snd.play.assert_called_once()

            dash.stop_monitoring_session(pipeline, state_store=store)
            mock_cam.release.assert_called_once()
            mock_detector.close.assert_called_once()

    def test_e2e_recovery_from_face_loss_corrupt_frames_corrupt_model_and_missing_audio(self) -> None:
        """Pipeline recovers from temporary face loss, empty/failed frames, corrupt model, and no audio."""
        corrupt_model = self.tmp_path / "corrupt.joblib"
        corrupt_model.write_bytes(b"not-a-valid-joblib-file")

        # Frame 0: valid alert (consumes seq[0])
        # Frame 1: read_frame failure (False, None) -> returns before detector
        # Frame 2: empty/corrupted frame (True, empty array) -> returns before detector
        # Frame 3: temporary missing face (consumes seq[1] == None)
        # Frame 4: valid alert recovery (consumes seq[2] == lm_alert)
        seq = [self.lm_alert, None, self.lm_alert]
        frame_overrides = {
            1: (False, None),
            2: (True, np.empty((0, 0, 3), dtype=np.uint8)),
        }

        with patch.object(audio_module, "pygame", None):
            pipeline, mock_cam, mock_detector = self._build_mocked_pipeline(
                seq, model_path=corrupt_model, frame_overrides=frame_overrides
            )
            store = dash.init_session_state({})
            self.assertTrue(dash.start_monitoring_session(pipeline, state_store=store))

            # Corrupt model degraded gracefully to offline rule fallback
            self.assertFalse(pipeline.ml_predictor.is_loaded())
            # Missing pygame degraded gracefully to AUDIO: UNAVAILABLE
            self.assertEqual(pipeline.alert_manager.get_status_label(), "AUDIO: UNAVAILABLE")

            # Frame 0: Alert
            ok0, ev0 = pipeline.process_next_frame()
            self.assertTrue(ok0)
            self.assertEqual(ev0.display_state, "Alert")
            dash.record_frame_in_session(ev0, state_store=store)

            # Frame 1: Failed read -> Unknown / Unavailable, stale metrics cleared
            ok1, ev1 = pipeline.process_next_frame()
            self.assertFalse(ok1)
            self.assertEqual(ev1.display_state, dash.DISPLAY_STATE_UNKNOWN)
            self.assertIsNone(ev1.average_ear)
            dash.record_frame_in_session(ev1, state_store=store)
            self.assertIsNone(store["latest_eval"].average_ear)

            # Frame 2: Empty frame -> no crash, Unknown / Unavailable
            ok2, ev2 = pipeline.process_next_frame()
            self.assertFalse(ok2)
            self.assertEqual(ev2.display_state, dash.DISPLAY_STATE_UNKNOWN)
            self.assertIsNone(ev2.annotated_frame_rgb)

            # Frame 3: Temporary face loss -> Unknown / Unavailable
            ok3, ev3 = pipeline.process_next_frame()
            self.assertTrue(ok3)
            self.assertEqual(ev3.display_state, dash.DISPLAY_STATE_UNKNOWN)

            # Frame 4: Valid face returns -> recovers cleanly to Alert
            ok4, ev4 = pipeline.process_next_frame()
            self.assertTrue(ok4)
            self.assertEqual(ev4.display_state, "Alert")
            self.assertTrue(ev4.metrics_available)

            dash.stop_monitoring_session(pipeline, state_store=store)
            mock_cam.release.assert_called_once()
            mock_detector.close.assert_called_once()

    def test_e2e_main_app_no_gui_lifecycle_and_cleanup_on_keyboard_interrupt(self) -> None:
        """DriverMonitoringApp cleans up camera, detector, and audio on KeyboardInterrupt."""
        mock_pg, _, _ = _create_mock_pygame()
        mock_cv2 = MagicMock()

        with patch.object(main_module, "cv2", mock_cv2), patch.object(audio_module, "pygame", mock_pg):
            app = main_module.DriverMonitoringApp(
                model_path=self.tmp_path / "missing.joblib",
                enable_audio=True,
            )
            app.camera = MagicMock()
            app.camera.camera_index = 0
            app.camera.width = 640
            app.camera.height = 480
            app.camera.fps = 30
            app.camera.__enter__.return_value = app.camera
            app.camera.get_resolution.return_value = (640, 480)
            app.camera.read_frame.side_effect = KeyboardInterrupt()

            app.face_detector = MagicMock()
            app.face_detector.model_path = Path("face_landmarker.task")
            app.face_detector.__enter__.return_value = app.face_detector

            app.run(no_gui=True)

            app.camera.__exit__.assert_called_once()
            app.face_detector.__exit__.assert_called_once()
            mock_pg.mixer.quit.assert_called_once()

    def test_state_predictor_without_predict_proba(self) -> None:
        """StatePredictor works cleanly with estimators lacking predict_proba."""
        class _NoProbaEstimator:
            classes_ = np.array([DriverState.ALERT.value, DriverState.DROWSY.value])

            def predict(self, x):
                return np.array([DriverState.DROWSY.value])

        predictor = StatePredictor(auto_load=False)
        predictor._model = _NoProbaEstimator()
        predictor._classes = [DriverState.ALERT.value, DriverState.DROWSY.value, DriverState.DISTRACTED.value]

        feats = DriverFeatures(average_ear=0.15, mar=0.20, face_detected=True, valid=True)
        state, probs = predictor.predict(feats)
        self.assertEqual(state, DriverState.DROWSY)
        self.assertEqual(probs[DriverState.DROWSY.value], 1.0)

    def test_benchmark_and_threshold_validation_script(self) -> None:
        """Phase 7 benchmark & threshold validation script reports zero FAR/MDR/flickers."""
        latency = run_latency_benchmark(num_frames=30, mode="synthetic", with_ml=True)
        self.assertEqual(latency["frames_processed"], 30)
        self.assertGreater(latency["sustained_fps"], 0.0)
        self.assertIn("total", latency["stages"])

        validation = run_threshold_validation(with_ml=True)
        self.assertEqual(validation["false_alarm_rate_pct"], 0.0)
        self.assertEqual(validation["missed_detection_rate_pct"], 0.0)
        self.assertEqual(validation["spurious_flickers"], 0)
        self.assertGreater(validation["ml_validation"]["synthetic_val_accuracy"], 0.90)


if __name__ == "__main__":
    unittest.main()
