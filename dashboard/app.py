"""Streamlit web dashboard application for real-time driver fatigue and distraction monitoring.

Phase 6 Operator Dashboard:
Integrates cleanly with the existing Phases 1-5 pipeline without duplicating core
computer vision, feature extraction, decision logic, or audio alert code:
- Video acquisition & mirroring: detection.video_capture.VideoCamera
- Facial landmark detection: detection.face_detection.FaceDetector
- Feature extraction: features.feature_extraction (FeatureExtractor, DriverFeatures)
- Hybrid classification: decision_engine.hybrid_classifier.HybridDecisionEngine
- Temporal rules: decision_engine.threshold_rules.TemporalRuleEngine
- ML inference: models.predict.StatePredictor
- Audio alerts: alerts.audio_alert.AlertManager
- Landmark & head pose overlays: visualization.draw_utils.Visualizer
- Centralized settings: config.settings

Architectural & Safety Guarantees:
1. Single camera ownership inside st.session_state (never spawn competing VideoCapture streams).
2. Unmirrored original sensor frames passed to FaceDetector and FeatureExtractor;
   horizontally mirrored frames used strictly for the live UI preview.
3. Strict invalid / missing face handling: whenever face_detected is False or
   DriverFeatures.valid is False, the UI immediately renders 'Unknown / Unavailable'
   and clears live telemetry indicators so stale metrics are never shown as current.
"""

from collections import deque
from dataclasses import asdict, dataclass
from datetime import datetime
from pathlib import Path
import sys
import time
from typing import Any, Callable, Deque, Dict, List, MutableMapping, Optional, Tuple

import joblib
import numpy as np
import pandas as pd
import streamlit as st

# Ensure project root is on sys.path when launched via `streamlit run dashboard/app.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import cv2
except ImportError:
    cv2 = None

from alerts.audio_alert import AlertManager
from config.settings import AppConfig, DriverState, SAVED_MODELS_DIR, settings
from decision_engine.hybrid_classifier import HybridDecisionEngine
from decision_engine.threshold_rules import TemporalRuleEngine
from detection.face_detection import FaceDetectionResult, FaceDetector
from detection.video_capture import VideoCamera
from features.feature_extraction import (
    BaselineCalibrator,
    DriverFeatures,
    FeatureExtractor,
    FeatureSmoother,
)
from models.predict import StatePredictor
from visualization.draw_utils import Visualizer

DISPLAY_STATE_UNKNOWN = "Unknown / Unavailable"

STATE_DISPLAY_LABELS: Dict[DriverState, str] = {
    DriverState.ALERT: "Alert",
    DriverState.DROWSY: "Drowsy",
    DriverState.DISTRACTED: "Distracted",
}

STATE_BADGE_STYLES: Dict[str, Dict[str, str]] = {
    "Alert": {"bg": "#14532d", "border": "#22c55e", "text": "#f0fdf4"},
    "Drowsy": {"bg": "#7f1d1d", "border": "#ef4444", "text": "#fef2f2"},
    "Distracted": {"bg": "#78350f", "border": "#f59e0b", "text": "#fffbeb"},
    DISPLAY_STATE_UNKNOWN: {"bg": "#334155", "border": "#94a3b8", "text": "#f8fafc"},
}

DEFAULT_TELEMETRY_HISTORY_LEN = 120
DEFAULT_MAX_EVENT_LOG = 200
MAX_CONSECUTIVE_FRAME_FAILURES = 15


@dataclass
class FrameEvaluation:
    """Normalized per-frame evaluation payload rendered by the Streamlit dashboard."""

    display_state: str = DISPLAY_STATE_UNKNOWN
    raw_state: Optional[DriverState] = None
    face_detected: bool = False
    features_valid: bool = False
    metrics_available: bool = False
    confidence: Optional[float] = None
    risk_score: Optional[float] = None
    left_ear: Optional[float] = None
    right_ear: Optional[float] = None
    average_ear: Optional[float] = None
    mar: Optional[float] = None
    pitch: Optional[float] = None
    yaw: Optional[float] = None
    roll: Optional[float] = None
    fps: float = 0.0
    timestamp: float = 0.0
    num_landmarks: int = 0
    trigger_reason: str = "Waiting for valid facial landmarks."
    arbitration_method: str = "unavailable"
    ml_loaded: bool = False
    ml_state: Optional[str] = None
    rule_state: Optional[str] = None
    audio_status: str = "AUDIO: UNAVAILABLE"
    annotated_frame_rgb: Optional[np.ndarray] = None


def get_default_sidebar_config(app_config: AppConfig = settings) -> Dict[str, Any]:
    """Return default dashboard configuration derived from config/settings.py."""
    return {
        "camera_index": int(app_config.camera.camera_index),
        "frame_width": int(app_config.camera.frame_width),
        "frame_height": int(app_config.camera.frame_height),
        "target_fps": int(app_config.camera.target_fps),
        "draw_mesh": False,
        "draw_pose_axes": bool(app_config.visualization.show_head_pose_axes),
        "enable_audio": bool(app_config.alerts.enable_audio),
        "alert_volume": float(app_config.alerts.volume),
        "alert_cooldown": float(app_config.alerts.cooldown_seconds),
        "ear_threshold": float(app_config.thresholds.ear_threshold),
        "ear_consec_frames": int(app_config.thresholds.ear_consec_frames),
        "mar_threshold": float(app_config.thresholds.mar_threshold),
        "mar_consec_frames": int(app_config.thresholds.mar_consec_frames),
        "head_pitch_threshold": float(app_config.thresholds.head_pitch_threshold),
        "head_yaw_threshold": float(app_config.thresholds.head_yaw_threshold),
        "head_roll_threshold": float(app_config.thresholds.head_roll_threshold),
        "distraction_consec_frames": int(app_config.thresholds.distraction_consec_frames),
        "ml_weight": float(app_config.models.hybrid_weight_ml),
        "rule_weight": float(app_config.models.hybrid_weight_rules),
        "auto_calibrate": True,
    }


def inspect_model_metadata(
    model_path: Optional[Path] = None,
    predictor: Optional[StatePredictor] = None,
    saved_models_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    """Inspect ML model artifact availability, version/mtime, and fallback mode."""
    target_path = Path(model_path) if model_path is not None else settings.models.model_path
    models_dir = Path(saved_models_dir) if saved_models_dir is not None else SAVED_MODELS_DIR

    available_artifacts: List[str] = []
    if models_dir.exists() and models_dir.is_dir():
        available_artifacts = sorted(
            p.name for p in models_dir.iterdir() if p.is_file() and p.suffix == ".joblib"
        )

    loaded = bool(predictor.is_loaded()) if predictor is not None else False
    artifact_exists = target_path.exists() and target_path.is_file()

    model_type = "Rule-Only Fallback"
    framework = "TemporalRuleEngine"
    version_label = "N/A (No trained ML artifact)"
    feature_columns = list(settings.models.feature_columns)

    if loaded and predictor is not None and getattr(predictor, "_model", None) is not None:
        model_type = type(predictor._model).__name__
        framework = "scikit-learn"
        feature_columns = list(getattr(predictor, "feature_columns", feature_columns))
        if artifact_exists:
            try:
                mtime_str = datetime.fromtimestamp(target_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
                version_label = f"Modified {mtime_str}"
            except OSError:
                version_label = "Loaded in memory"
        else:
            version_label = "Loaded in memory"
    elif artifact_exists:
        try:
            mtime_str = datetime.fromtimestamp(target_path.stat().st_mtime).strftime("%Y-%m-%d %H:%M")
            version_label = f"Modified {mtime_str}"
        except OSError:
            version_label = "Artifact present"

        try:
            raw_obj = joblib.load(target_path)
            if isinstance(raw_obj, dict):
                model_type = str(
                    raw_obj.get("model_type")
                    or type(raw_obj.get("model")).__name__
                )
                framework = str(raw_obj.get("framework", "scikit-learn"))
                if raw_obj.get("version"):
                    version_label = str(raw_obj["version"])
                if raw_obj.get("feature_columns"):
                    feature_columns = [str(c) for c in raw_obj["feature_columns"]]
            else:
                model_type = type(raw_obj).__name__
                framework = "scikit-learn"
        except Exception:
            if not loaded:
                model_type = "Unreadable Artifact (Rule Fallback)"

    if loaded and predictor is not None:
        if model_type == "Rule-Only Fallback" and getattr(predictor, "_model", None) is not None:
            model_type = type(predictor._model).__name__
            framework = "scikit-learn"
        notice = (
            f"Hybrid ML + Rules active using {target_path.name} "
            f"({model_type}, {version_label})."
        )
        mode = "Hybrid (ML + Rules)"
    elif not available_artifacts:
        mode = "Rule-Only Fallback"
        notice = (
            "No trained ML model (.joblib) found in models/saved_models/. "
            "Operating safely in deterministic Rule-Only Fallback mode. "
            "Run `python models/train_model.py --generate-synthetic` or train on real data to enable ML fusion."
        )
    else:
        mode = "Rule-Only Fallback"
        notice = (
            f"Configured ML artifact `{target_path.name}` is not loaded. "
            "Operating safely in deterministic Rule-Only Fallback mode."
        )

    return {
        "loaded": loaded,
        "artifact_exists": artifact_exists,
        "model_path": str(target_path),
        "model_filename": target_path.name,
        "mode": mode,
        "model_type": model_type,
        "framework": framework,
        "version": version_label,
        "feature_columns": feature_columns,
        "available_artifacts": available_artifacts,
        "notice": notice,
    }


def _compute_risk_score(
    state: DriverState,
    confidence: float,
    clf_result: Optional[Dict[str, Any]],
) -> float:
    """Derive a 0-100 driver risk percentage from classification outputs."""
    ml_probs = (clf_result or {}).get("ml_probabilities") or {}
    if ml_probs and state == DriverState.ALERT:
        risk_prob = float(ml_probs.get(DriverState.DROWSY.value, 0.0)) + float(
            ml_probs.get(DriverState.DISTRACTED.value, 0.0)
        )
        return round(max(0.0, min(100.0, risk_prob * 100.0)), 1)

    if state in (DriverState.DROWSY, DriverState.DISTRACTED):
        return round(max(0.0, min(100.0, float(confidence) * 100.0)), 1)

    return round(max(0.0, min(100.0, (1.0 - float(confidence)) * 100.0)), 1)


def evaluate_frame_result(
    features: Optional[DriverFeatures],
    clf_result: Optional[Dict[str, Any]],
    current_state: Optional[DriverState],
    fps: float = 0.0,
    num_landmarks: int = 0,
    audio_status: str = "AUDIO: UNAVAILABLE",
    annotated_frame_rgb: Optional[np.ndarray] = None,
) -> FrameEvaluation:
    """Convert raw pipeline outputs into a UI-safe FrameEvaluation contract.

    Strictly enforces Requirement 2.3: whenever face_detected is False or
    DriverFeatures.valid is False, display_state becomes 'Unknown / Unavailable'
    and all physiological/pose/confidence indicators are cleared to None.
    """
    is_valid = bool(features is not None and features.face_detected and features.valid)
    ts = (
        float(features.timestamp)
        if features is not None and features.timestamp
        else time.time()
    )
    clf_meta = clf_result or {}

    if not is_valid:
        return FrameEvaluation(
            display_state=DISPLAY_STATE_UNKNOWN,
            raw_state=None,
            face_detected=bool(features.face_detected) if features is not None else False,
            features_valid=False,
            metrics_available=False,
            confidence=None,
            risk_score=None,
            left_ear=None,
            right_ear=None,
            average_ear=None,
            mar=None,
            pitch=None,
            yaw=None,
            roll=None,
            fps=round(float(fps), 1),
            timestamp=ts,
            num_landmarks=int(num_landmarks),
            trigger_reason="Face missing or facial landmarks unavailable.",
            arbitration_method=str(clf_meta.get("arbitration_method", "unavailable")),
            ml_loaded=bool(clf_meta.get("ml_loaded", False)),
            ml_state=None,
            rule_state=None,
            audio_status=audio_status,
            annotated_frame_rgb=annotated_frame_rgb,
        )

    resolved_state = current_state or DriverState.ALERT
    display_label = STATE_DISPLAY_LABELS.get(resolved_state, DISPLAY_STATE_UNKNOWN)
    confidence = float(clf_meta.get("hybrid_confidence", 1.0))
    confidence = max(0.0, min(1.0, confidence))
    risk_score = _compute_risk_score(resolved_state, confidence, clf_meta)

    rule_telemetry = clf_meta.get("rule_telemetry") or {}
    trigger_reason = str(rule_telemetry.get("trigger_reason", "Driver attentive and alert."))

    ml_state_obj = clf_meta.get("ml_state")
    ml_state_str = (
        STATE_DISPLAY_LABELS.get(ml_state_obj, getattr(ml_state_obj, "value", str(ml_state_obj)))
        if ml_state_obj is not None
        else None
    )
    rule_state_obj = clf_meta.get("rule_state")
    rule_state_str = (
        STATE_DISPLAY_LABELS.get(rule_state_obj, getattr(rule_state_obj, "value", str(rule_state_obj)))
        if rule_state_obj is not None
        else None
    )

    avg_ear = float(features.average_ear if features.average_ear > 0 else features.ear)

    return FrameEvaluation(
        display_state=display_label,
        raw_state=resolved_state,
        face_detected=True,
        features_valid=True,
        metrics_available=True,
        confidence=round(confidence, 3),
        risk_score=risk_score,
        left_ear=round(float(features.left_ear), 3),
        right_ear=round(float(features.right_ear), 3),
        average_ear=round(avg_ear, 3),
        mar=round(float(features.mar), 3),
        pitch=round(float(features.pitch), 1),
        yaw=round(float(features.yaw), 1),
        roll=round(float(features.roll), 1),
        fps=round(float(fps), 1),
        timestamp=ts,
        num_landmarks=int(num_landmarks),
        trigger_reason=trigger_reason,
        arbitration_method=str(clf_meta.get("arbitration_method", "rule_fallback")),
        ml_loaded=bool(clf_meta.get("ml_loaded", False)),
        ml_state=ml_state_str,
        rule_state=rule_state_str,
        audio_status=audio_status,
        annotated_frame_rgb=annotated_frame_rgb,
    )


def sanitize_metrics_for_display(evaluation: Optional[FrameEvaluation]) -> Dict[str, str]:
    """Format current telemetry readouts, clearing all feature values when invalid."""
    if evaluation is None or not evaluation.metrics_available:
        return {
            "state": DISPLAY_STATE_UNKNOWN,
            "face_status": "Missing",
            "confidence": "--",
            "risk_score": "--",
            "left_ear": "--",
            "right_ear": "--",
            "average_ear": "--",
            "mar": "--",
            "pitch": "--",
            "yaw": "--",
            "roll": "--",
            "fps": f"{evaluation.fps:.1f}" if evaluation is not None else "0.0",
        }

    return {
        "state": evaluation.display_state,
        "face_status": "Detected",
        "confidence": f"{(evaluation.confidence or 0.0) * 100:.0f}%",
        "risk_score": f"{(evaluation.risk_score or 0.0):.1f}%",
        "left_ear": f"{evaluation.left_ear:.3f}",
        "right_ear": f"{evaluation.right_ear:.3f}",
        "average_ear": f"{evaluation.average_ear:.3f}",
        "mar": f"{evaluation.mar:.3f}",
        "pitch": f"{evaluation.pitch:+.1f}°",
        "yaw": f"{evaluation.yaw:+.1f}°",
        "roll": f"{evaluation.roll:+.1f}°",
        "fps": f"{evaluation.fps:.1f}",
    }


def _bgr_to_rgb(frame: np.ndarray) -> np.ndarray:
    """Convert an OpenCV BGR image array into RGB for Streamlit display."""
    if cv2 is not None:
        return cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return frame[:, :, ::-1].copy()


class DashboardPipeline:
    """Manages a single shared CV/ML/Audio pipeline for the Streamlit session."""

    def __init__(
        self,
        config_overrides: Optional[Dict[str, Any]] = None,
        camera_factory: Optional[Callable[..., VideoCamera]] = None,
        detector_factory: Optional[Callable[..., FaceDetector]] = None,
        feature_extractor: Optional[FeatureExtractor] = None,
        hybrid_classifier: Optional[HybridDecisionEngine] = None,
        alert_manager: Optional[AlertManager] = None,
        visualizer: Optional[Visualizer] = None,
        model_path: Optional[Path] = None,
    ) -> None:
        cfg = get_default_sidebar_config()
        if config_overrides:
            cfg.update(config_overrides)
        self._config = cfg

        self._camera_factory = camera_factory or VideoCamera
        self._detector_factory = detector_factory or FaceDetector

        self.camera: Optional[VideoCamera] = None
        self.face_detector: Optional[FaceDetector] = None
        self.feature_extractor: FeatureExtractor = feature_extractor or FeatureExtractor()
        self.feature_smoother: FeatureSmoother = FeatureSmoother(alpha_ear_mar=0.80, alpha_pose=0.45)
        self.calibrator: BaselineCalibrator = BaselineCalibrator(warmup_frames=25)
        self._applied_ear_calibration: bool = False
        self._manual_ear_override: Optional[float] = (
            float(config_overrides["ear_threshold"])
            if config_overrides and "ear_threshold" in config_overrides
            else None
        )

        if hybrid_classifier is not None:
            self.hybrid_classifier = hybrid_classifier
            self.rule_engine = hybrid_classifier.rule_engine
            self.ml_predictor = hybrid_classifier.ml_predictor
        else:
            self.rule_engine = TemporalRuleEngine(
                ear_threshold=cfg["ear_threshold"],
                ear_consec_frames=cfg["ear_consec_frames"],
                mar_threshold=cfg["mar_threshold"],
                mar_consec_frames=cfg["mar_consec_frames"],
                head_pitch_threshold=cfg["head_pitch_threshold"],
                head_yaw_threshold=cfg["head_yaw_threshold"],
                head_roll_threshold=cfg["head_roll_threshold"],
                distraction_consec_frames=cfg["distraction_consec_frames"],
            )
            self.ml_predictor = StatePredictor(model_path=model_path or settings.models.model_path)
            self.hybrid_classifier = HybridDecisionEngine(
                rule_engine=self.rule_engine,
                ml_predictor=self.ml_predictor,
                ml_weight=cfg["ml_weight"],
                rule_weight=cfg["rule_weight"],
            )

        self.alert_manager: AlertManager = alert_manager or AlertManager(
            enabled=cfg["enable_audio"],
            cooldown=cfg["alert_cooldown"],
            volume=cfg["alert_volume"],
        )
        self.visualizer: Visualizer = visualizer or Visualizer()
        self.last_error: Optional[str] = None
        self.last_audio_warning: Optional[str] = None
        self.latest_display_frame_bgr: Optional[np.ndarray] = None

    def is_running(self) -> bool:
        """Return True if the pipeline holds an open camera stream."""
        return self.camera is not None and self.camera.is_opened()

    def start(self, config_overrides: Optional[Dict[str, Any]] = None) -> bool:
        """Acquire the single webcam stream, detector, and audio manager cleanly."""
        if config_overrides:
            self.update_runtime_settings(config_overrides)

        cam_idx = int(self._config["camera_index"])
        width = int(self._config["frame_width"])
        height = int(self._config["frame_height"])
        fps = int(self._config["target_fps"])

        # Reuse existing open camera if configuration matches; otherwise release before reopening.
        if self.camera is not None and self.camera.is_opened():
            same_cam = (
                self.camera.camera_index == cam_idx
                and self.camera.width == width
                and self.camera.height == height
                and self.camera.fps == fps
            )
            if same_cam and self.face_detector is not None:
                self.last_error = None
                return True
            self.stop()

        self.last_error = None
        self.last_audio_warning = None

        # 1. Initialize non-blocking audio manager (non-fatal if unavailable)
        try:
            audio_ok = self.alert_manager.initialize()
            if not audio_ok:
                self.last_audio_warning = self.alert_manager.unavailable_reason
        except Exception as exc:
            self.last_audio_warning = str(exc)

        # 2. Initialize single VideoCamera instance
        try:
            camera = self._camera_factory(
                camera_index=cam_idx,
                width=width,
                height=height,
                fps=fps,
            )
            camera.start()
            self.camera = camera
        except Exception as exc:
            self.last_error = f"Camera initialization failed: {exc}"
            self.stop()
            return False

        # 3. Initialize MediaPipe FaceDetector
        try:
            detector = self._detector_factory(
                model_path=settings.mediapipe.model_path,
                max_num_faces=settings.mediapipe.max_num_faces,
                min_detection_confidence=settings.mediapipe.min_face_detection_confidence,
                min_presence_confidence=settings.mediapipe.min_face_presence_confidence,
                min_tracking_confidence=settings.mediapipe.min_tracking_confidence,
            )
            detector.initialize()
            self.face_detector = detector
        except Exception as exc:
            self.last_error = f"Face detector initialization failed: {exc}"
            self.stop()
            return False

        self.hybrid_classifier.reset()
        self.feature_smoother.reset()
        self.calibrator.reset()
        self._applied_ear_calibration = False
        return True

    def update_runtime_settings(self, config_overrides: Dict[str, Any]) -> None:
        """Apply live sidebar threshold, weight, and audio updates without reopening camera."""
        self._config.update(config_overrides)
        cfg = self._config

        # Rule thresholds
        new_ear_th = float(cfg["ear_threshold"])
        if abs(new_ear_th - float(settings.thresholds.ear_threshold)) > 1e-6:
            self._manual_ear_override = new_ear_th
            self.rule_engine.ear_threshold = new_ear_th
        elif not self._applied_ear_calibration:
            self.rule_engine.ear_threshold = new_ear_th
        self.rule_engine.ear_consec_frames = int(cfg["ear_consec_frames"])
        self.rule_engine.mar_threshold = float(cfg["mar_threshold"])
        self.rule_engine.mar_consec_frames = int(cfg["mar_consec_frames"])
        self.rule_engine.head_pitch_threshold = float(cfg["head_pitch_threshold"])
        self.rule_engine.head_yaw_threshold = float(cfg["head_yaw_threshold"])
        self.rule_engine.head_roll_threshold = float(cfg["head_roll_threshold"])
        self.rule_engine.distraction_consec_frames = int(cfg["distraction_consec_frames"])

        # Hybrid weights (normalized)
        ml_w = max(0.0, float(cfg["ml_weight"]))
        rule_w = max(0.0, float(cfg["rule_weight"]))
        total_w = ml_w + rule_w
        if total_w > 0:
            self.hybrid_classifier.ml_weight = ml_w / total_w
            self.hybrid_classifier.rule_weight = rule_w / total_w
        else:
            self.hybrid_classifier.ml_weight = 0.5
            self.hybrid_classifier.rule_weight = 0.5

        # Audio controls
        self.alert_manager.cooldown = max(0.0, float(cfg["alert_cooldown"]))
        self.alert_manager.set_volume(float(cfg["alert_volume"]))
        self.alert_manager.set_enabled(bool(cfg["enable_audio"]))

    def process_next_frame(
        self,
        draw_mesh: Optional[bool] = None,
        draw_pose_axes: Optional[bool] = None,
    ) -> Tuple[bool, FrameEvaluation]:
        """Capture one unmirrored frame, run inference, trigger alerts, and mirror preview."""
        if self.camera is None or not self.camera.is_opened() or self.face_detector is None:
            return False, evaluate_frame_result(
                features=None,
                clf_result=None,
                current_state=None,
                fps=0.0,
                audio_status=self.alert_manager.get_status_label(),
            )

        use_mesh = self._config["draw_mesh"] if draw_mesh is None else bool(draw_mesh)
        use_pose_axes = (
            self._config["draw_pose_axes"] if draw_pose_axes is None else bool(draw_pose_axes)
        )

        success, frame = self.camera.read_frame()
        if (
            not success
            or frame is None
            or not isinstance(frame, np.ndarray)
            or frame.size == 0
        ):
            return False, evaluate_frame_result(
                features=None,
                clf_result=None,
                current_state=None,
                fps=self.camera.get_fps(),
                audio_status=self.alert_manager.get_status_label(),
            )

        # 1. Run landmark detection strictly on the unmirrored original sensor frame
        detection: FaceDetectionResult = self.face_detector.detect_landmarks(frame)

        # 2. Extract physiological & head pose features strictly from unmirrored landmarks
        raw_features: DriverFeatures = self.feature_extractor.extract_features(
            detection.landmarks if detection.has_face else None,
            frame.shape,
            timestamp=time.time(),
        )
        features = self.feature_smoother.smooth(raw_features)
        if self._config.get("auto_calibrate", True):
            features = self.calibrator.update(features)
            if (
                self.calibrator.calibrated
                and not self._applied_ear_calibration
                and self._manual_ear_override is None
            ):
                rec_ear = self.calibrator.recommended_ear_threshold()
                if rec_ear is not None:
                    self.rule_engine.ear_threshold = rec_ear
                    self._applied_ear_calibration = True

        # 3. Classify driver state via HybridDecisionEngine
        current_state, clf_result = self.hybrid_classifier.decide(features)

        # 4. Trigger non-blocking audio alert if hazardous state confirmed
        self.alert_manager.trigger_alert(current_state)

        # 5. Annotate an unmirrored copy with contours & head pose axes, then mirror strictly for UI
        annotated_original = frame.copy()
        if detection.has_face and detection.landmarks is not None:
            annotated_original = self.visualizer.draw_landmarks(
                annotated_original,
                detection.landmarks,
                draw_mesh=use_mesh,
                draw_contours=True,
                draw_eyes=True,
                draw_mouth=True,
                draw_irises=True,
            )
            if use_pose_axes and features.face_detected and features.valid:
                nose_pts = self.face_detector.get_landmark_points_2d(
                    detection.landmarks,
                    frame.shape,
                    indices=[settings.landmarks.NOSE_TIP],
                )
                if len(nose_pts) > 0:
                    nose_pt = (int(nose_pts[0][0]), int(nose_pts[0][1]))
                    annotated_original = self.visualizer.draw_head_pose_axes(
                        annotated_original,
                        features.pitch,
                        features.yaw,
                        features.roll,
                        nose_pt,
                    )

        mirrored_bgr = self.camera.mirror_frame(annotated_original)
        if not detection.has_face:
            mirrored_bgr = self.visualizer.draw_face_not_detected_banner(mirrored_bgr)

        self.latest_display_frame_bgr = mirrored_bgr
        display_rgb = _bgr_to_rgb(mirrored_bgr)
        measured_fps = self.camera.get_fps()

        evaluation = evaluate_frame_result(
            features=features,
            clf_result=clf_result,
            current_state=current_state,
            fps=measured_fps,
            num_landmarks=detection.num_landmarks,
            audio_status=self.alert_manager.get_status_label(),
            annotated_frame_rgb=display_rgb,
        )
        return True, evaluation

    def recalibrate(self) -> None:
        """Reset baseline calibration and smoothing state for fresh neutral pose/EAR capture."""
        self.feature_smoother.reset()
        self.calibrator.reset()
        self._applied_ear_calibration = False
        if self._manual_ear_override is None:
            self.rule_engine.ear_threshold = float(self._config.get("ear_threshold", settings.thresholds.ear_threshold))

    def save_current_screenshot(self) -> Optional[Path]:
        """Save the latest mirrored preview frame to disk if camera is available."""
        if self.camera is None or self.latest_display_frame_bgr is None:
            return None
        try:
            return self.camera.save_screenshot(self.latest_display_frame_bgr)
        except Exception:
            return None

    def stop(self) -> None:
        """Release camera, face detector, and audio resources cleanly."""
        if self.camera is not None:
            try:
                self.camera.release()
            except Exception:
                pass
            finally:
                self.camera = None

        if self.face_detector is not None:
            try:
                self.face_detector.close()
            except Exception:
                pass
            finally:
                self.face_detector = None

        if self.alert_manager is not None:
            try:
                self.alert_manager.close()
            except Exception:
                pass

        self.latest_display_frame_bgr = None


def init_session_state(state_store: Optional[MutableMapping[str, Any]] = None) -> MutableMapping[str, Any]:
    """Initialize required dashboard session keys without overwriting active state."""
    store = st.session_state if state_store is None else state_store
    defaults: Dict[str, Any] = {
        "is_running": False,
        "session_start_time": None,
        "accumulated_duration_sec": 0.0,
        "drowsy_episodes": 0,
        "distracted_episodes": 0,
        "last_episode_state": None,
        "event_history": [],
        "telemetry_history": deque(maxlen=DEFAULT_TELEMETRY_HISTORY_LEN),
        "latest_eval": None,
        "camera_error": None,
        "pipeline": None,
        "last_screenshot_path": None,
    }
    for key, val in defaults.items():
        if key not in store:
            store[key] = val
    return store


def reset_session_metrics(state_store: Optional[MutableMapping[str, Any]] = None) -> None:
    """Clear session counters, alert log history, and rolling chart buffers."""
    store = init_session_state(state_store)
    now = time.time()
    store["accumulated_duration_sec"] = 0.0
    store["session_start_time"] = now if store.get("is_running") else None
    store["drowsy_episodes"] = 0
    store["distracted_episodes"] = 0
    store["last_episode_state"] = None
    store["event_history"] = []
    store["telemetry_history"].clear()
    store["latest_eval"] = None
    store["last_screenshot_path"] = None


def get_session_duration_seconds(
    state_store: Optional[MutableMapping[str, Any]] = None,
    now: Optional[float] = None,
) -> float:
    """Compute total monitored duration in seconds for the current session."""
    store = init_session_state(state_store)
    base = float(store.get("accumulated_duration_sec", 0.0))
    start_ts = store.get("session_start_time")
    if store.get("is_running") and start_ts is not None:
        current = time.time() if now is None else float(now)
        base += max(0.0, current - float(start_ts))
    return base


def format_duration(seconds: float) -> str:
    """Format elapsed seconds as HH:MM:SS."""
    total = max(0, int(seconds))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def record_frame_in_session(
    evaluation: FrameEvaluation,
    state_store: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Update rolling telemetry charts, episode counters, and event history safely."""
    store = init_session_state(state_store)
    store["latest_eval"] = evaluation

    # Append telemetry point; use None/NaN when invalid so stale numbers are never plotted as current
    time_label = datetime.fromtimestamp(evaluation.timestamp).strftime("%H:%M:%S.%f")[:-4]
    if evaluation.metrics_available:
        telemetry_row = {
            "time": time_label,
            "left_ear": evaluation.left_ear,
            "right_ear": evaluation.right_ear,
            "average_ear": evaluation.average_ear,
            "mar": evaluation.mar,
            "pitch": evaluation.pitch,
            "yaw": evaluation.yaw,
            "roll": evaluation.roll,
        }
    else:
        telemetry_row = {
            "time": time_label,
            "left_ear": np.nan,
            "right_ear": np.nan,
            "average_ear": np.nan,
            "mar": np.nan,
            "pitch": np.nan,
            "yaw": np.nan,
            "roll": np.nan,
        }
    store["telemetry_history"].append(telemetry_row)

    # Track distinct episode transitions for Drowsy & Distracted (ignore Unknown / Unavailable)
    prev_state = store.get("last_episode_state")
    curr_state = evaluation.display_state
    if curr_state != prev_state:
        if curr_state == "Drowsy":
            store["drowsy_episodes"] = int(store.get("drowsy_episodes", 0)) + 1
            _append_event_log(store, evaluation)
        elif curr_state == "Distracted":
            store["distracted_episodes"] = int(store.get("distracted_episodes", 0)) + 1
            _append_event_log(store, evaluation)
        store["last_episode_state"] = curr_state


def _append_event_log(store: MutableMapping[str, Any], evaluation: FrameEvaluation) -> None:
    """Prepend a timestamped hazardous episode entry to session event history."""
    entry = {
        "Timestamp": datetime.fromtimestamp(evaluation.timestamp).strftime("%Y-%m-%d %H:%M:%S"),
        "State": evaluation.display_state,
        "Confidence": f"{(evaluation.confidence or 0.0) * 100:.0f}%",
        "Risk (%)": f"{(evaluation.risk_score or 0.0):.1f}%",
        "EAR": f"{evaluation.average_ear:.3f}" if evaluation.average_ear is not None else "--",
        "MAR": f"{evaluation.mar:.3f}" if evaluation.mar is not None else "--",
        "Reason": evaluation.trigger_reason,
    }
    history: List[Dict[str, Any]] = list(store.get("event_history", []))
    history.insert(0, entry)
    store["event_history"] = history[:DEFAULT_MAX_EVENT_LOG]


def start_monitoring_session(
    pipeline: DashboardPipeline,
    config_overrides: Optional[Dict[str, Any]] = None,
    state_store: Optional[MutableMapping[str, Any]] = None,
) -> bool:
    """Start camera + pipeline inside session state without duplicating camera handles."""
    store = init_session_state(state_store)
    store["camera_error"] = None
    ok = pipeline.start(config_overrides)
    if ok:
        store["is_running"] = True
        store["session_start_time"] = time.time()
        store["last_episode_state"] = None
    else:
        store["is_running"] = False
        store["camera_error"] = pipeline.last_error or "Unable to start monitoring pipeline."
    return ok


def stop_monitoring_session(
    pipeline: Optional[DashboardPipeline],
    state_store: Optional[MutableMapping[str, Any]] = None,
) -> None:
    """Stop camera stream cleanly, accumulate duration, and clear stale live metrics."""
    store = init_session_state(state_store)
    if store.get("is_running") and store.get("session_start_time") is not None:
        store["accumulated_duration_sec"] = get_session_duration_seconds(store)
    store["session_start_time"] = None
    store["is_running"] = False
    store["last_episode_state"] = None

    if pipeline is not None:
        pipeline.stop()

    # Clear live feature readout so stale values are never displayed while stopped
    audio_label = (
        pipeline.alert_manager.get_status_label()
        if pipeline is not None and pipeline.alert_manager is not None
        else "AUDIO: UNAVAILABLE"
    )
    store["latest_eval"] = evaluate_frame_result(
        features=None,
        clf_result=None,
        current_state=None,
        fps=0.0,
        audio_status=audio_label,
    )


def setup_page_config() -> None:
    """Configure Streamlit browser title, icon, and wide responsive layout."""
    st.set_page_config(
        page_title="Driver Fatigue & Distraction Monitor",
        page_icon="🚗",
        layout="wide",
        initial_sidebar_state="expanded",
    )


def render_header() -> None:
    """Render application header and single-camera operational caption."""
    st.title("🚗 Driver Fatigue & Distraction Detection System")
    st.caption(
        "Real-Time Vision-Based Driver Safety Telemetry • Single-Pipeline Mode "
        "(do not run `python main.py` concurrently on the same webcam)"
    )


def render_sidebar(
    pipeline: Optional[DashboardPipeline] = None,
    state_store: Optional[MutableMapping[str, Any]] = None,
) -> Dict[str, Any]:
    """Render interactive sidebar controls for camera, audio, thresholds, and model status."""
    store = init_session_state(state_store)
    defaults = get_default_sidebar_config()

    st.sidebar.header("🎛️ Operator Controls")

    # Camera stream start / stop controls
    col_start, col_stop = st.sidebar.columns(2)
    start_clicked = col_start.button(
        "▶ Start",
        use_container_width=True,
        disabled=bool(store.get("is_running")),
        type="primary",
    )
    stop_clicked = col_stop.button(
        "⏹ Stop",
        use_container_width=True,
        disabled=not bool(store.get("is_running")),
    )

    col_snap, col_reset = st.sidebar.columns(2)
    screenshot_clicked = col_snap.button(
        "📸 Snapshot",
        use_container_width=True,
        disabled=not bool(store.get("is_running")),
    )
    reset_stats_clicked = col_reset.button("↺ Clear Stats", use_container_width=True)
    recalibrate_clicked = st.sidebar.button(
        "🎯 Recalibrate Neutral Pose & EAR",
        use_container_width=True,
        disabled=not bool(store.get("is_running")),
    )
    auto_calibrate = st.sidebar.checkbox(
        "Auto-Calibrate Neutral Baseline",
        value=defaults["auto_calibrate"],
        help="Automatically compensates for webcam tilt and personal open-eye EAR during the first ~1s.",
    )

    st.sidebar.divider()
    st.sidebar.subheader("📷 Camera & Preview")
    camera_index = st.sidebar.number_input(
        "Camera Index",
        min_value=0,
        max_value=10,
        value=defaults["camera_index"],
        step=1,
        disabled=bool(store.get("is_running")),
        help="Stop monitoring before switching hardware camera indices.",
    )
    resolution_label = st.sidebar.selectbox(
        "Capture Resolution",
        options=["640x480", "1280x720", "800x600"],
        index=0,
        disabled=bool(store.get("is_running")),
    )
    width_str, height_str = resolution_label.split("x")
    draw_mesh = st.sidebar.checkbox("Draw 468-pt Face Mesh", value=defaults["draw_mesh"])
    draw_pose_axes = st.sidebar.checkbox("Draw 3D Head Pose Axes", value=defaults["draw_pose_axes"])

    st.sidebar.divider()
    st.sidebar.subheader("🔊 Audio Alert Controls")
    enable_audio = st.sidebar.toggle("Audio Alerts Enabled", value=defaults["enable_audio"])
    alert_volume = st.sidebar.slider(
        "Alert Volume",
        min_value=0.0,
        max_value=1.0,
        value=defaults["alert_volume"],
        step=0.05,
    )
    alert_cooldown = st.sidebar.slider(
        "Cooldown (seconds)",
        min_value=0.5,
        max_value=15.0,
        value=defaults["alert_cooldown"],
        step=0.5,
    )

    audio_status_slot = st.sidebar.empty()
    if pipeline is not None:
        _render_sidebar_audio_status(audio_status_slot, pipeline)

    st.sidebar.divider()
    st.sidebar.subheader("📐 Active Detection Thresholds")
    st.sidebar.caption("Defaults loaded from `config/settings.py`.")

    ear_threshold = st.sidebar.slider(
        "EAR Threshold (Eye Closure)",
        min_value=0.10,
        max_value=0.40,
        value=defaults["ear_threshold"],
        step=0.01,
    )
    ear_consec_frames = st.sidebar.slider(
        "EAR Consecutive Frames",
        min_value=3,
        max_value=60,
        value=defaults["ear_consec_frames"],
        step=1,
    )
    mar_threshold = st.sidebar.slider(
        "MAR Threshold (Yawning)",
        min_value=0.30,
        max_value=1.00,
        value=defaults["mar_threshold"],
        step=0.02,
    )
    mar_consec_frames = st.sidebar.slider(
        "MAR Consecutive Frames",
        min_value=3,
        max_value=60,
        value=defaults["mar_consec_frames"],
        step=1,
    )
    head_pitch_threshold = st.sidebar.slider(
        "Head Pitch Limit (°)",
        min_value=5.0,
        max_value=45.0,
        value=defaults["head_pitch_threshold"],
        step=1.0,
    )
    head_yaw_threshold = st.sidebar.slider(
        "Head Yaw Limit (°)",
        min_value=5.0,
        max_value=60.0,
        value=defaults["head_yaw_threshold"],
        step=1.0,
    )
    head_roll_threshold = st.sidebar.slider(
        "Head Roll Limit (°)",
        min_value=5.0,
        max_value=45.0,
        value=defaults["head_roll_threshold"],
        step=1.0,
    )
    distraction_consec_frames = st.sidebar.slider(
        "Distraction Consecutive Frames",
        min_value=5,
        max_value=90,
        value=defaults["distraction_consec_frames"],
        step=1,
    )
    ml_weight = st.sidebar.slider(
        "Hybrid ML Weight (1 - Rule Weight)",
        min_value=0.0,
        max_value=1.0,
        value=defaults["ml_weight"],
        step=0.05,
    )

    st.sidebar.divider()
    st.sidebar.subheader("🧠 Model Metadata")
    predictor = pipeline.ml_predictor if pipeline is not None else StatePredictor()
    model_meta = inspect_model_metadata(predictor=predictor)
    st.sidebar.markdown(f"- **Mode:** `{model_meta['mode']}`")
    st.sidebar.markdown(f"- **Model File:** `{model_meta['model_filename']}`")
    st.sidebar.markdown(f"- **Estimator:** `{model_meta['model_type']}`")
    st.sidebar.markdown(f"- **Version:** `{model_meta['version']}`")
    if not model_meta["loaded"]:
        st.sidebar.warning(model_meta["notice"])

    return {
        "camera_index": int(camera_index),
        "frame_width": int(width_str),
        "frame_height": int(height_str),
        "target_fps": defaults["target_fps"],
        "draw_mesh": bool(draw_mesh),
        "draw_pose_axes": bool(draw_pose_axes),
        "enable_audio": bool(enable_audio),
        "alert_volume": float(alert_volume),
        "alert_cooldown": float(alert_cooldown),
        "ear_threshold": float(ear_threshold),
        "ear_consec_frames": int(ear_consec_frames),
        "mar_threshold": float(mar_threshold),
        "mar_consec_frames": int(mar_consec_frames),
        "head_pitch_threshold": float(head_pitch_threshold),
        "head_yaw_threshold": float(head_yaw_threshold),
        "head_roll_threshold": float(head_roll_threshold),
        "distraction_consec_frames": int(distraction_consec_frames),
        "ml_weight": float(ml_weight),
        "rule_weight": round(1.0 - float(ml_weight), 3),
        "start_clicked": bool(start_clicked),
        "stop_clicked": bool(stop_clicked),
        "screenshot_clicked": bool(screenshot_clicked),
        "reset_stats_clicked": bool(reset_stats_clicked),
        "recalibrate_clicked": bool(recalibrate_clicked),
        "auto_calibrate": bool(auto_calibrate),
        "audio_status_slot": audio_status_slot,
        "model_meta": model_meta,
    }


def _render_sidebar_audio_status(slot: Any, pipeline: DashboardPipeline) -> None:
    """Update the sidebar audio subsystem status indicator."""
    audio_status = pipeline.alert_manager.get_status_label()
    with slot.container():
        st.caption(f"Audio Subsystem: **{audio_status}**")
        if "UNAVAILABLE" in audio_status and pipeline.last_audio_warning:
            st.info(f"Audio unavailable: {pipeline.last_audio_warning}")


def render_live_panel(
    evaluation: Optional[FrameEvaluation],
    is_running: bool,
    video_container: Optional[Any] = None,
    status_container: Optional[Any] = None,
) -> None:
    """Render the live mirrored webcam stream and color-coded driver state badge."""
    formatted = sanitize_metrics_for_display(evaluation)
    display_state = formatted["state"]
    style = STATE_BADGE_STYLES.get(display_state, STATE_BADGE_STYLES[DISPLAY_STATE_UNKNOWN])

    target_video = video_container if video_container is not None else st
    with target_video:
        if (
            is_running
            and evaluation is not None
            and evaluation.annotated_frame_rgb is not None
        ):
            st.image(
                evaluation.annotated_frame_rgb,
                channels="RGB",
                use_container_width=True,
                caption="Mirrored Live Preview (Inference runs on unmirrored sensor frames)",
            )
        elif is_running:
            st.info("Waiting for camera frame...")
        else:
            st.info("Camera stream stopped. Click **▶ Start** in the sidebar to begin monitoring.")

    target_status = status_container if status_container is not None else st
    with target_status:
        badge_html = (
            f"<div style='padding:16px;border-radius:10px;"
            f"background:{style['bg']};border:2px solid {style['border']};"
            f"color:{style['text']};margin-bottom:12px;'>"
            f"<div style='font-size:0.8rem;opacity:0.85;text-transform:uppercase;"
            f"letter-spacing:0.06em;'>Current Driver State</div>"
            f"<div style='font-size:1.75rem;font-weight:700;margin-top:4px;'>"
            f"{display_state}</div>"
            f"</div>"
        )
        st.markdown(badge_html, unsafe_allow_html=True)

        c1, c2 = st.columns(2)
        c1.metric("Confidence", formatted["confidence"])
        c2.metric("Risk Score", formatted["risk_score"])

        c3, c4 = st.columns(2)
        c3.metric("Face Status", formatted["face_status"])
        c4.metric("Live FPS", formatted["fps"])

        if evaluation is not None:
            st.caption(f"Trigger / Status: {evaluation.trigger_reason}")
            if evaluation.metrics_available:
                st.caption(
                    f"Arbitration: `{evaluation.arbitration_method}` | "
                    f"Rule: `{evaluation.rule_state or 'N/A'}` | "
                    f"ML: `{evaluation.ml_state or 'Offline'}` | "
                    f"`{evaluation.audio_status}`"
                )
            else:
                st.warning(
                    "Face missing or landmarks invalid — telemetry reset to **Unknown / Unavailable**."
                )


def render_metrics_panel(
    result: Optional[FrameEvaluation] = None,
    telemetry_history: Optional[Deque[Dict[str, Any]]] = None,
    metrics_container: Optional[Any] = None,
    charts_container: Optional[Any] = None,
) -> None:
    """Render real-time numerical EAR/MAR/Head-Pose readouts and rolling time-series charts."""
    formatted = sanitize_metrics_for_display(result)
    target_metrics = metrics_container if metrics_container is not None else st

    with target_metrics:
        st.subheader("📊 Real-Time Telemetry")
        e1, e2, e3, e4 = st.columns(4)
        e1.metric("EAR (Average)", formatted["average_ear"])
        e2.metric("EAR (Left)", formatted["left_ear"])
        e3.metric("EAR (Right)", formatted["right_ear"])
        e4.metric("MAR (Mouth)", formatted["mar"])

        p1, p2, p3 = st.columns(3)
        p1.metric("Head Pitch", formatted["pitch"])
        p2.metric("Head Yaw", formatted["yaw"])
        p3.metric("Head Roll", formatted["roll"])

    target_charts = charts_container if charts_container is not None else st
    with target_charts:
        if telemetry_history and len(telemetry_history) > 0:
            df = pd.DataFrame(list(telemetry_history)).set_index("time")
            ch1, ch2 = st.columns(2)
            with ch1:
                st.caption("EAR & MAR Rolling Telemetry")
                st.line_chart(df[["left_ear", "right_ear", "average_ear", "mar"]], height=220)
            with ch2:
                st.caption("3D Head Pose Angles (°)")
                st.line_chart(df[["pitch", "yaw", "roll"]], height=220)
        else:
            st.caption("Rolling telemetry charts will appear once frames are captured.")


def render_session_panel(
    state_store: Optional[MutableMapping[str, Any]] = None,
    session_container: Optional[Any] = None,
) -> None:
    """Render session duration, episode counters, and timestamped alert event log."""
    store = init_session_state(state_store)
    duration_str = format_duration(get_session_duration_seconds(store))
    drowsy_count = int(store.get("drowsy_episodes", 0))
    distracted_count = int(store.get("distracted_episodes", 0))
    events = list(store.get("event_history", []))

    target = session_container if session_container is not None else st
    with target:
        st.subheader("📋 Session Summary & Event History")
        s1, s2, s3 = st.columns(3)
        s1.metric("Session Duration", duration_str)
        s2.metric("Drowsy Episodes", drowsy_count)
        s3.metric("Distracted Episodes", distracted_count)

        if events:
            st.dataframe(pd.DataFrame(events), use_container_width=True, hide_index=True)
        else:
            st.info("No Drowsy or Distracted episodes recorded in this session yet.")


def main() -> None:
    """Main dashboard entry point orchestrating layout, session pipeline, and live loop."""
    setup_page_config()
    store = init_session_state()

    if store.get("pipeline") is None:
        store["pipeline"] = DashboardPipeline()
    pipeline: DashboardPipeline = store["pipeline"]

    render_header()
    sidebar_cfg = render_sidebar(pipeline=pipeline, state_store=store)

    if sidebar_cfg["reset_stats_clicked"]:
        reset_session_metrics(store)

    if sidebar_cfg.get("recalibrate_clicked"):
        pipeline.recalibrate()

    if sidebar_cfg["screenshot_clicked"]:
        saved = pipeline.save_current_screenshot()
        store["last_screenshot_path"] = str(saved) if saved else None

    if sidebar_cfg["start_clicked"]:
        if start_monitoring_session(pipeline, config_overrides=sidebar_cfg, state_store=store):
            st.rerun()
    elif sidebar_cfg["stop_clicked"]:
        stop_monitoring_session(pipeline, state_store=store)
        st.rerun()
    else:
        pipeline.update_runtime_settings(sidebar_cfg)

    _render_sidebar_audio_status(sidebar_cfg["audio_status_slot"], pipeline)

    model_meta = sidebar_cfg["model_meta"]
    if not model_meta["loaded"]:
        st.info(model_meta["notice"])

    if store.get("camera_error"):
        st.error(store["camera_error"])

    if store.get("last_screenshot_path"):
        st.success(f"Screenshot saved: `{store['last_screenshot_path']}`")

    # Allocate placeholders once outside the streaming loop to avoid widget ID duplication
    left_col, right_col = st.columns([3, 2])
    video_slot = left_col.empty()
    status_slot = right_col.empty()
    metrics_slot = st.empty()
    charts_slot = st.empty()
    session_slot = st.empty()

    if not store.get("is_running"):
        render_live_panel(
            store.get("latest_eval"),
            is_running=False,
            video_container=video_slot.container(),
            status_container=status_slot.container(),
        )
        render_metrics_panel(
            store.get("latest_eval"),
            telemetry_history=store.get("telemetry_history"),
            metrics_container=metrics_slot.container(),
            charts_container=charts_slot.container(),
        )
        render_session_panel(state_store=store, session_container=session_slot.container())
        return

    consecutive_failures = 0
    while store.get("is_running"):
        try:
            frame_ok, evaluation = pipeline.process_next_frame(
                draw_mesh=sidebar_cfg["draw_mesh"],
                draw_pose_axes=sidebar_cfg["draw_pose_axes"],
            )
        except Exception as exc:
            store["camera_error"] = f"Monitoring stream stopped due to error: {exc}"
            stop_monitoring_session(pipeline, state_store=store)
            st.error(store["camera_error"])
            break

        if not frame_ok:
            consecutive_failures += 1
            record_frame_in_session(evaluation, state_store=store)
            if consecutive_failures >= MAX_CONSECUTIVE_FRAME_FAILURES:
                store["camera_error"] = (
                    "Camera stream disconnected or failed to deliver frames. "
                    "Check hardware connection and click Start to retry."
                )
                stop_monitoring_session(pipeline, state_store=store)
                st.error(store["camera_error"])
                break
        else:
            consecutive_failures = 0
            record_frame_in_session(evaluation, state_store=store)

        render_live_panel(
            store.get("latest_eval"),
            is_running=bool(store.get("is_running")),
            video_container=video_slot.container(),
            status_container=status_slot.container(),
        )
        render_metrics_panel(
            store.get("latest_eval"),
            telemetry_history=store.get("telemetry_history"),
            metrics_container=metrics_slot.container(),
            charts_container=charts_slot.container(),
        )
        render_session_panel(state_store=store, session_container=session_slot.container())
        time.sleep(0.03)


if __name__ == "__main__":
    main()
