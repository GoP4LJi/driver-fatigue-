"""Vercel-compatible FastAPI entrypoint for the Driver Fatigue and Distraction Detection System.

This serverless API preserves the desktop OpenCV application (main.py) and
Streamlit dashboard (dashboard/app.py) while exposing a browser-compatible REST API
under /api/* for Vercel deployment.

Key architectural constraints:
- Exports a top-level FastAPI instance named `app`.
- Never opens a server-side webcam (`cv2.VideoCapture` is never called).
- Reuses existing FeatureExtractor, FeatureSmoother, BaselineCalibrator,
  TemporalRuleEngine, StatePredictor, and HybridDecisionEngine modules.
- Automatically preserves Rule-Only Fallback when no ML model artifact is present.
- Serves static frontend files from `public/` for local development (`uvicorn api.index:app`).
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
import os
from pathlib import Path
import platform
import sys
import threading
import time
from typing import Any, Dict, List, Optional, Tuple, Union

# Ensure project root is accessible regardless of working directory
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from config.settings import DriverState, settings
from decision_engine.hybrid_classifier import HybridDecisionEngine
from decision_engine.threshold_rules import TemporalRuleEngine
from features.feature_extraction import (
    BaselineCalibrator,
    DriverFeatures,
    FeatureExtractor,
    FeatureSmoother,
)
from models.predict import StatePredictor

try:
    import cv2  # noqa: F401
    _OPENCV_AVAILABLE = True
except ImportError:
    _OPENCV_AVAILABLE = False


# ---------------------------------------------------------------------------
# Lightweight landmark compatibility adapter
# ---------------------------------------------------------------------------

@dataclass
class _LandmarkPoint:
    """Minimal MediaPipe NormalizedLandmark-compatible container."""
    x: float
    y: float
    z: float = 0.0


def _build_landmark_array(
    landmarks: Optional[List[Union[List[float], Dict[str, float]]]],
    landmarks_map: Optional[Dict[str, Union[List[float], Dict[str, float]]]],
) -> Optional[List[_LandmarkPoint]]:
    """Convert either a full landmark list or sparse index map into a 478-point list.

    Accepts:
      - `landmarks`: list of `[x, y(, z)]` or `{"x": ..., "y": ..., "z": ...}` (>= 468 items)
      - `landmarks_map`: dict mapping stringified landmark index -> `[x, y(, z)]` or `{"x": ..., "y": ...}`
    """
    def _to_point(raw: Union[List[float], Dict[str, float]]) -> _LandmarkPoint:
        if isinstance(raw, dict):
            return _LandmarkPoint(
                x=float(raw.get("x", 0.0)),
                y=float(raw.get("y", 0.0)),
                z=float(raw.get("z", 0.0)),
            )
        if isinstance(raw, (list, tuple)) and len(raw) >= 2:
            return _LandmarkPoint(
                x=float(raw[0]),
                y=float(raw[1]),
                z=float(raw[2]) if len(raw) >= 3 else 0.0,
            )
        raise ValueError("Invalid landmark point format.")

    if landmarks is not None and len(landmarks) > 0:
        if len(landmarks) < 468:
            raise ValueError(
                f"Expected at least 468 landmarks when passing full list, got {len(landmarks)}."
            )
        return [_to_point(item) for item in landmarks]

    if landmarks_map is not None and len(landmarks_map) > 0:
        # Allocate 478 slots initialized at origin so index lookups succeed cleanly
        buffer = [_LandmarkPoint(0.0, 0.0, 0.0) for _ in range(478)]
        for raw_idx, raw_pt in landmarks_map.items():
            idx = int(raw_idx)
            if idx < 0:
                raise ValueError(f"Landmark index must be non-negative, got {idx}.")
            if idx >= len(buffer):
                buffer.extend(_LandmarkPoint(0.0, 0.0, 0.0) for _ in range(idx - len(buffer) + 1))
            buffer[idx] = _to_point(raw_pt)
        return buffer

    return None


# ---------------------------------------------------------------------------
# Pydantic request / response schemas
# ---------------------------------------------------------------------------

class ThresholdOverrides(BaseModel):
    """Optional per-request physiological and temporal threshold overrides."""
    ear_threshold: Optional[float] = Field(default=None, ge=0.05, le=0.50)
    ear_consec_frames: Optional[int] = Field(default=None, ge=1, le=300)
    mar_threshold: Optional[float] = Field(default=None, ge=0.20, le=1.20)
    mar_consec_frames: Optional[int] = Field(default=None, ge=1, le=300)
    head_pitch_threshold: Optional[float] = Field(default=None, ge=5.0, le=60.0)
    head_yaw_threshold: Optional[float] = Field(default=None, ge=5.0, le=60.0)
    head_roll_threshold: Optional[float] = Field(default=None, ge=5.0, le=60.0)
    distraction_consec_frames: Optional[int] = Field(default=None, ge=1, le=300)


class CounterSnapshot(BaseModel):
    """Stateless temporal counter snapshot for serverless round-tripping across requests."""
    closed_eyes_counter: int = Field(default=0, ge=0)
    yawn_counter: int = Field(default=0, ge=0)
    distraction_counter: int = Field(default=0, ge=0)
    missing_face_counter: int = Field(default=0, ge=0)
    recovery_counter: int = Field(default=0, ge=0)
    current_state: DriverState = Field(default=DriverState.ALERT)


class LandmarkAnalysisRequest(BaseModel):
    """Request payload for /api/analyze/landmarks."""
    session_id: str = Field(default="default", min_length=1, max_length=64)
    frame_width: int = Field(default=640, ge=64, le=4096)
    frame_height: int = Field(default=480, ge=64, le=4096)
    face_detected: bool = Field(default=True)
    landmarks: Optional[List[Union[List[float], Dict[str, float]]]] = None
    landmarks_map: Optional[Dict[str, Union[List[float], Dict[str, float]]]] = None
    timestamp: Optional[float] = None
    use_smoothing: bool = Field(default=True)
    use_calibration: bool = Field(default=True)
    thresholds: Optional[ThresholdOverrides] = None
    counters: Optional[CounterSnapshot] = None


class FeatureAnalysisRequest(BaseModel):
    """Request payload for /api/analyze/features."""
    session_id: str = Field(default="default", min_length=1, max_length=64)
    ear: float = Field(default=0.30, ge=0.0, le=1.5)
    left_ear: Optional[float] = Field(default=None, ge=0.0, le=1.5)
    right_ear: Optional[float] = Field(default=None, ge=0.0, le=1.5)
    mar: float = Field(default=0.12, ge=0.0, le=2.0)
    pitch: float = Field(default=0.0, ge=-180.0, le=180.0)
    yaw: float = Field(default=0.0, ge=-180.0, le=180.0)
    roll: float = Field(default=0.0, ge=-180.0, le=180.0)
    face_detected: bool = Field(default=True)
    valid: bool = Field(default=True)
    timestamp: Optional[float] = None
    thresholds: Optional[ThresholdOverrides] = None
    counters: Optional[CounterSnapshot] = None


class ResetSessionRequest(BaseModel):
    """Request payload for /api/session/reset."""
    session_id: str = Field(default="default", min_length=1, max_length=64)


# ---------------------------------------------------------------------------
# Bounded per-session pipeline manager
# ---------------------------------------------------------------------------

class _SessionPipeline:
    """Isolated per-session pipeline reusing FeatureExtractor and HybridDecisionEngine."""

    def __init__(self, ml_predictor: StatePredictor) -> None:
        self.feature_extractor = FeatureExtractor()
        self.feature_smoother = FeatureSmoother(alpha_ear_mar=0.80, alpha_pose=0.45)
        self.calibrator = BaselineCalibrator(warmup_frames=25)
        self._applied_ear_calibration = False

        th = settings.thresholds
        rule_engine = TemporalRuleEngine(
            ear_threshold=th.ear_threshold,
            ear_consec_frames=th.ear_consec_frames,
            mar_threshold=th.mar_threshold,
            mar_consec_frames=th.mar_consec_frames,
            head_pitch_threshold=th.head_pitch_threshold,
            head_yaw_threshold=th.head_yaw_threshold,
            head_roll_threshold=th.head_roll_threshold,
            distraction_consec_frames=th.distraction_consec_frames,
        )
        self.hybrid_classifier = HybridDecisionEngine(
            rule_engine=rule_engine,
            ml_predictor=ml_predictor,
            ml_weight=settings.models.hybrid_weight_ml,
            rule_weight=settings.models.hybrid_weight_rules,
            smoothing_window=5,
        )
        self.last_access = time.time()

    def apply_thresholds(self, overrides: Optional[ThresholdOverrides]) -> None:
        if overrides is None:
            return
        re = self.hybrid_classifier.rule_engine
        if overrides.ear_threshold is not None and not self._applied_ear_calibration:
            re.ear_threshold = float(overrides.ear_threshold)
        if overrides.ear_consec_frames is not None:
            re.ear_consec_frames = int(overrides.ear_consec_frames)
        if overrides.mar_threshold is not None:
            re.mar_threshold = float(overrides.mar_threshold)
        if overrides.mar_consec_frames is not None:
            re.mar_consec_frames = int(overrides.mar_consec_frames)
        if overrides.head_pitch_threshold is not None:
            re.head_pitch_threshold = float(overrides.head_pitch_threshold)
        if overrides.head_yaw_threshold is not None:
            re.head_yaw_threshold = float(overrides.head_yaw_threshold)
        if overrides.head_roll_threshold is not None:
            re.head_roll_threshold = float(overrides.head_roll_threshold)
        if overrides.distraction_consec_frames is not None:
            re.distraction_consec_frames = int(overrides.distraction_consec_frames)

    def apply_counters(self, counters: Optional[CounterSnapshot]) -> None:
        if counters is None:
            return
        re = self.hybrid_classifier.rule_engine
        re.closed_eyes_counter = counters.closed_eyes_counter
        re.yawn_counter = counters.yawn_counter
        re.distraction_counter = counters.distraction_counter
        re.missing_face_counter = counters.missing_face_counter
        re.recovery_counter = counters.recovery_counter
        re._current_state = counters.current_state

    def export_counters(self) -> Dict[str, Any]:
        re = self.hybrid_classifier.rule_engine
        return {
            "closed_eyes_counter": re.closed_eyes_counter,
            "yawn_counter": re.yawn_counter,
            "distraction_counter": re.distraction_counter,
            "missing_face_counter": re.missing_face_counter,
            "recovery_counter": re.recovery_counter,
            "current_state": re._current_state.value,
        }

    def reset(self) -> None:
        self.feature_smoother.reset()
        self.calibrator.reset()
        self._applied_ear_calibration = False
        self.hybrid_classifier.rule_engine.ear_threshold = settings.thresholds.ear_threshold
        self.hybrid_classifier.reset()


class _SessionStore:
    """Thread-safe bounded LRU store for active inference sessions."""

    MAX_SESSIONS = 128

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._sessions: OrderedDict[str, _SessionPipeline] = OrderedDict()
        # Shared predictor attempts loading optional serialized ML artifact once;
        # stays gracefully offline (Rule-Only Fallback) when absent.
        self.shared_predictor = StatePredictor(
            model_path=settings.models.model_path,
            auto_load=True,
        )

    def get(self, session_id: str) -> _SessionPipeline:
        with self._lock:
            pipeline = self._sessions.get(session_id)
            if pipeline is None:
                pipeline = _SessionPipeline(self.shared_predictor)
                self._sessions[session_id] = pipeline
                if len(self._sessions) > self.MAX_SESSIONS:
                    self._sessions.popitem(last=False)
            else:
                self._sessions.move_to_end(session_id)
            pipeline.last_access = time.time()
            return pipeline

    def reset(self, session_id: str) -> None:
        with self._lock:
            pipeline = self._sessions.get(session_id)
            if pipeline is not None:
                pipeline.reset()


_store = _SessionStore()


# ---------------------------------------------------------------------------
# FastAPI application setup
# ---------------------------------------------------------------------------

app = FastAPI(
    title="Driver Fatigue and Distraction Detection API",
    description=(
        "Vercel-compatible FastAPI backend reusing the existing feature extraction "
        "and hybrid decision-engine pipeline (with automatic rule-only fallback)."
    ),
    version="1.0.0",
    docs_url="/api/docs",
    openapi_url="/api/openapi.json",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["GET", "POST", "OPTIONS"],
    allow_headers=["*"],
)


def _format_decision_response(
    pipeline: _SessionPipeline,
    features: DriverFeatures,
    driver_state: DriverState,
    clf_result: Dict[str, Any],
) -> Dict[str, Any]:
    """Serialize DriverFeatures + HybridDecisionEngine result into JSON-safe dict."""
    rule_telemetry = clf_result.get("rule_telemetry", {})
    rule_state = clf_result.get("rule_state")
    ml_state = clf_result.get("ml_state")

    return {
        "driver_state": driver_state.value,
        "confidence": clf_result.get("hybrid_confidence", 0.0),
        "arbitration_method": clf_result.get("arbitration_method", "rule_fallback"),
        "ml_loaded": bool(clf_result.get("ml_loaded", False)),
        "ml_state": ml_state.value if isinstance(ml_state, DriverState) else ml_state,
        "ml_confidence": clf_result.get("ml_confidence", 0.0),
        "ml_probabilities": clf_result.get("ml_probabilities", {}),
        "rule_state": rule_state.value if isinstance(rule_state, DriverState) else rule_state,
        "rule_confidence": clf_result.get("rule_confidence", 0.0),
        "is_safety_override": bool(clf_result.get("is_safety_override", False)),
        "trigger_reason": rule_telemetry.get("trigger_reason", ""),
        "features": {
            "timestamp": features.timestamp,
            "left_ear": round(float(features.left_ear), 4),
            "right_ear": round(float(features.right_ear), 4),
            "average_ear": round(float(features.average_ear), 4),
            "mar": round(float(features.mar), 4),
            "pitch": round(float(features.pitch), 2),
            "yaw": round(float(features.yaw), 2),
            "roll": round(float(features.roll), 2),
            "face_detected": bool(features.face_detected),
            "valid": bool(features.valid),
        },
        "calibration": {
            "calibrated": pipeline.calibrator.calibrated,
            "progress": round(float(pipeline.calibrator.progress), 3),
            "recommended_ear_threshold": pipeline.calibrator.recommended_ear_threshold(),
            "pitch_offset": round(float(pipeline.calibrator.pitch_offset), 2),
            "yaw_offset": round(float(pipeline.calibrator.yaw_offset), 2),
            "roll_offset": round(float(pipeline.calibrator.roll_offset), 2),
        },
        "counters": pipeline.export_counters(),
        "rule_telemetry": {
            "closed_eyes_counter": rule_telemetry.get("closed_eyes_counter", 0),
            "yawn_counter": rule_telemetry.get("yawn_counter", 0),
            "distraction_counter": rule_telemetry.get("distraction_counter", 0),
            "missing_face_counter": rule_telemetry.get("missing_face_counter", 0),
            "recovery_counter": rule_telemetry.get("recovery_counter", 0),
            "is_eye_closed": bool(rule_telemetry.get("is_eye_closed", False)),
            "is_yawning": bool(rule_telemetry.get("is_yawning", False)),
            "is_distracted": bool(rule_telemetry.get("is_distracted", False)),
            "ear_threshold": rule_telemetry.get("ear_threshold", settings.thresholds.ear_threshold),
            "mar_threshold": rule_telemetry.get("mar_threshold", settings.thresholds.mar_threshold),
        },
    }


@app.get("/api/health")
def health_check() -> Dict[str, Any]:
    """Verify FastAPI service health, runtime environment, and module availability."""
    ml_loaded = _store.shared_predictor.is_loaded()
    return {
        "status": "ok",
        "service": "driver-fatigue-detection-api",
        "version": "1.0.0",
        "runtime": "vercel" if os.getenv("VERCEL") else "local",
        "python_version": platform.python_version(),
        "server_camera": False,
        "opencv_available": _OPENCV_AVAILABLE,
        "ml_model_loaded": ml_loaded,
        "ml_model_path": str(settings.models.model_path.name),
        "arbitration_mode": "hybrid" if ml_loaded else "rule_fallback",
        "components": {
            "feature_extractor": "ready",
            "eye_detector": "ready",
            "mouth_detector": "ready",
            "head_pose_estimator": "ready" if _OPENCV_AVAILABLE else "unavailable_without_cv2",
            "temporal_rule_engine": "ready",
            "hybrid_decision_engine": "ready",
        },
    }


@app.get("/api/config")
def get_config() -> Dict[str, Any]:
    """Return default detection thresholds and model metadata for frontend controls."""
    th = settings.thresholds
    return {
        "thresholds": {
            "ear_threshold": th.ear_threshold,
            "ear_consec_frames": th.ear_consec_frames,
            "mar_threshold": th.mar_threshold,
            "mar_consec_frames": th.mar_consec_frames,
            "head_pitch_threshold": th.head_pitch_threshold,
            "head_yaw_threshold": th.head_yaw_threshold,
            "head_roll_threshold": th.head_roll_threshold,
            "distraction_consec_frames": th.distraction_consec_frames,
        },
        "ml_model_loaded": _store.shared_predictor.is_loaded(),
        "arbitration_mode": "hybrid" if _store.shared_predictor.is_loaded() else "rule_fallback",
        "landmark_indices": {
            "left_eye": list(settings.landmarks.LEFT_EYE),
            "right_eye": list(settings.landmarks.RIGHT_EYE),
            "mouth": list(settings.landmarks.MOUTH),
            "head_pose": list(settings.landmarks.HEAD_POSE),
        },
    }


@app.post("/api/analyze/landmarks")
def analyze_landmarks(payload: LandmarkAnalysisRequest) -> Dict[str, Any]:
    """Extract EAR/MAR/Head Pose from browser-detected facial landmarks and classify state."""
    pipeline = _store.get(payload.session_id)
    pipeline.apply_thresholds(payload.thresholds)
    pipeline.apply_counters(payload.counters)

    ts = payload.timestamp if payload.timestamp is not None else time.time()

    try:
        landmark_array = (
            _build_landmark_array(payload.landmarks, payload.landmarks_map)
            if payload.face_detected
            else None
        )
    except (ValueError, TypeError) as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc

    raw_features = pipeline.feature_extractor.extract_features(
        landmark_array,
        (payload.frame_height, payload.frame_width),
        timestamp=ts,
    )

    features = (
        pipeline.feature_smoother.smooth(raw_features)
        if payload.use_smoothing
        else raw_features
    )

    if payload.use_calibration:
        features = pipeline.calibrator.update(features)
        if pipeline.calibrator.calibrated and not pipeline._applied_ear_calibration:
            rec_ear = pipeline.calibrator.recommended_ear_threshold()
            if rec_ear is not None and (
                payload.thresholds is None or payload.thresholds.ear_threshold is None
            ):
                pipeline.hybrid_classifier.rule_engine.ear_threshold = rec_ear
                pipeline._applied_ear_calibration = True

    driver_state, clf_result = pipeline.hybrid_classifier.decide(features)
    return _format_decision_response(pipeline, features, driver_state, clf_result)


@app.post("/api/analyze/features")
def analyze_features(payload: FeatureAnalysisRequest) -> Dict[str, Any]:
    """Classify precomputed physiological/pose features via HybridDecisionEngine."""
    pipeline = _store.get(payload.session_id)
    pipeline.apply_thresholds(payload.thresholds)
    pipeline.apply_counters(payload.counters)

    ts = payload.timestamp if payload.timestamp is not None else time.time()
    left_ear = payload.left_ear if payload.left_ear is not None else payload.ear
    right_ear = payload.right_ear if payload.right_ear is not None else payload.ear

    features = DriverFeatures(
        timestamp=ts,
        left_ear=left_ear,
        right_ear=right_ear,
        average_ear=payload.ear,
        mar=payload.mar,
        pitch=payload.pitch,
        yaw=payload.yaw,
        roll=payload.roll,
        face_detected=payload.face_detected,
        valid=payload.valid if payload.face_detected else False,
        ear=payload.ear,
    )

    driver_state, clf_result = pipeline.hybrid_classifier.decide(features)
    return _format_decision_response(pipeline, features, driver_state, clf_result)


@app.post("/api/session/reset")
def reset_session(payload: ResetSessionRequest) -> Dict[str, Any]:
    """Reset smoothing, calibration, and temporal counters for a session."""
    _store.reset(payload.session_id)
    return {"status": "reset", "session_id": payload.session_id}


# Mount static browser frontend for local development (`uvicorn api.index:app`).
# On Vercel, `public/` is served directly by the edge CDN.
_PUBLIC_DIR = PROJECT_ROOT / "public"
if _PUBLIC_DIR.is_dir():
    app.mount("/", StaticFiles(directory=str(_PUBLIC_DIR), html=True), name="public")
