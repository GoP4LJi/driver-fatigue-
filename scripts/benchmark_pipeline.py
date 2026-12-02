"""End-to-end performance benchmarking and threshold validation script (Phase 7).

Measures per-frame throughput (FPS) and stage-by-stage latency (ms):
- Video frame acquisition
- Facial landmark detection
- Physiological & 3D pose feature extraction (EAR, MAR, Pitch, Yaw, Roll)
- Hybrid Decision Engine classification (rule-fallback and optional ML fusion)
- Visual HUD & mirroring rendering

Also evaluates false-alarm rate, missed-detection rate, and state transition
stability across documented edge-case sequences (attentive baseline, natural
blinks vs. prolonged eye closure, sustained yawning, head turns, and brief
face occlusion) against thresholds in `config/settings.py`.
"""

import argparse
from dataclasses import dataclass
import json
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Dict, List, Optional, Tuple
from unittest.mock import MagicMock

import numpy as np

# Ensure project root is importable when executed as `python scripts/benchmark_pipeline.py`
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

try:
    import cv2
except ImportError:
    cv2 = None

from config.settings import AppConfig, DriverState, settings
from decision_engine.hybrid_classifier import HybridDecisionEngine
from decision_engine.threshold_rules import TemporalRuleEngine
from detection.face_detection import FaceDetectionResult, FaceDetector, mp as fd_mp
from detection.head_pose import HeadPoseEstimator, HeadPoseResult
from detection.video_capture import VideoCamera
from features.feature_extraction import DriverFeatures, FeatureExtractor
from models.predict import StatePredictor
from models.train_model import ModelTrainer, generate_synthetic_testing_data
from visualization.draw_utils import Visualizer


@dataclass
class _MockLandmark:
    x: float
    y: float
    z: float = 0.0


def build_synthetic_landmarks(
    scenario: str = "alert",
    frame_shape: Tuple[int, int] = (480, 640),
) -> Optional[List[_MockLandmark]]:
    """Create a 478-point synthetic landmark list for pipeline benchmarking."""
    if scenario == "missing":
        return None

    h, w = frame_shape
    landmarks = [_MockLandmark(x=0.5, y=0.5, z=0.0) for _ in range(478)]

    # Eye vertical half-opening controls EAR: ~0.03 -> open (~0.30), ~0.008 -> closed (~0.10)
    eye_dy = 0.008 if scenario == "drowsy_eyes" else 0.032

    # Left eye: (362, 385, 387, 263, 373, 380)
    landmarks[362] = _MockLandmark(x=0.55, y=0.35)
    landmarks[263] = _MockLandmark(x=0.65, y=0.35)
    landmarks[385] = _MockLandmark(x=0.58, y=0.35 - eye_dy)
    landmarks[380] = _MockLandmark(x=0.58, y=0.35 + eye_dy)
    landmarks[387] = _MockLandmark(x=0.62, y=0.35 - eye_dy)
    landmarks[373] = _MockLandmark(x=0.62, y=0.35 + eye_dy)

    # Right eye: (33, 160, 158, 133, 153, 144)
    landmarks[33] = _MockLandmark(x=0.35, y=0.35)
    landmarks[133] = _MockLandmark(x=0.45, y=0.35)
    landmarks[160] = _MockLandmark(x=0.38, y=0.35 - eye_dy)
    landmarks[144] = _MockLandmark(x=0.38, y=0.35 + eye_dy)
    landmarks[158] = _MockLandmark(x=0.42, y=0.35 - eye_dy)
    landmarks[153] = _MockLandmark(x=0.42, y=0.35 + eye_dy)

    # Mouth: (13, 14, 78, 308) -> MAR ~0.18 normal vs ~0.81 yawn
    mouth_dy = 0.065 if scenario == "drowsy_yawn" else 0.015
    landmarks[78] = _MockLandmark(x=0.42, y=0.65)
    landmarks[308] = _MockLandmark(x=0.58, y=0.65)
    landmarks[13] = _MockLandmark(x=0.50, y=0.65 - mouth_dy)
    landmarks[14] = _MockLandmark(x=0.50, y=0.65 + mouth_dy)

    # Head pose landmarks: (1, 199, 33, 263, 61, 291)
    yaw_shift = -35.0 if scenario == "distracted_yaw" else 0.0
    landmarks[1] = _MockLandmark(x=(320.0 + yaw_shift) / w, y=240.0 / h)
    landmarks[199] = _MockLandmark(x=(320.0 + yaw_shift * 0.7) / w, y=340.0 / h)
    landmarks[61] = _MockLandmark(x=(270.0 + yaw_shift * 0.6) / w, y=290.0 / h)
    landmarks[291] = _MockLandmark(x=(370.0 + yaw_shift * 0.6) / w, y=290.0 / h)

    return landmarks


def _summarize_timings(samples_ms: List[float]) -> Dict[str, float]:
    """Compute summary latency statistics (ms) for a stage."""
    if not samples_ms:
        return {"mean_ms": 0.0, "p50_ms": 0.0, "p95_ms": 0.0, "max_ms": 0.0}
    arr = np.array(samples_ms, dtype=np.float64)
    return {
        "mean_ms": round(float(np.mean(arr)), 3),
        "p50_ms": round(float(np.percentile(arr, 50)), 3),
        "p95_ms": round(float(np.percentile(arr, 95)), 3),
        "max_ms": round(float(np.max(arr)), 3),
    }


def _train_temp_ml_model(tmp_dir: Path) -> Path:
    """Train a temporary RandomForest artifact strictly for benchmark/validation testing."""
    csv_path = tmp_dir / "synthetic_bench.csv"
    model_path = tmp_dir / "bench_model.joblib"
    generate_synthetic_testing_data(output_path=csv_path, n_samples=300, random_state=42)
    trainer = ModelTrainer(model_type="random_forest", random_state=42)
    trainer.run_pipeline(dataset_path=csv_path, output_model_path=model_path, test_size=0.2)
    return model_path


def run_latency_benchmark(
    num_frames: int = 300,
    mode: str = "auto",
    camera_index: int = 0,
    video_path: Optional[Path] = None,
    with_ml: bool = False,
    draw_mesh: bool = False,
    app_config: AppConfig = settings,
) -> Dict[str, Any]:
    """Benchmark stage-by-stage per-frame latency and sustained FPS.

    Args:
        num_frames: Number of frames to profile.
        mode: One of 'auto', 'webcam', 'video', or 'synthetic'.
        camera_index: Hardware webcam index for 'webcam' mode.
        video_path: Recorded video path for 'video' mode.
        with_ml: If True, benchmarks ML fusion using loaded or temporary synthetic RF model.
        draw_mesh: Whether to include full 468-pt mesh rendering in HUD timing.
        app_config: Centralized AppConfig instance.

    Returns:
        Dict[str, Any]: Benchmark metrics including FPS and per-stage latency breakdowns.
    """
    resolved_mode = mode
    if mode == "auto":
        if video_path is not None:
            resolved_mode = "video"
        elif cv2 is not None and fd_mp is not None and app_config.mediapipe.model_path.exists():
            resolved_mode = "webcam"
        else:
            resolved_mode = "synthetic"

    temp_dir_ctx = tempfile.TemporaryDirectory()
    temp_dir = Path(temp_dir_ctx.name)

    try:
        model_path = app_config.models.model_path
        if with_ml and not model_path.exists():
            model_path = _train_temp_ml_model(temp_dir)

        predictor = StatePredictor(model_path=model_path) if with_ml else StatePredictor(
            model_path=temp_dir / "absent_model.joblib"
        )
        rule_engine = TemporalRuleEngine()
        hybrid = HybridDecisionEngine(rule_engine=rule_engine, ml_predictor=predictor)
        visualizer = Visualizer()

        timings: Dict[str, List[float]] = {
            "capture": [],
            "landmark": [],
            "feature": [],
            "classify": [],
            "render": [],
            "total": [],
        }
        frames_processed = 0
        hardware_used = False
        notes: List[str] = []

        if resolved_mode == "webcam":
            if cv2 is None or fd_mp is None:
                raise RuntimeError("Webcam benchmark requires both opencv-python (cv2) and mediapipe.")
            hardware_used = True
            extractor = FeatureExtractor()
            with VideoCamera(
                camera_index=camera_index,
                width=app_config.camera.frame_width,
                height=app_config.camera.frame_height,
                fps=app_config.camera.target_fps,
            ) as cam, FaceDetector() as detector:
                for _ in range(num_frames):
                    t0 = time.perf_counter()
                    ok, frame = cam.read_frame()
                    t1 = time.perf_counter()
                    if not ok or frame is None:
                        continue

                    det = detector.detect_landmarks(frame)
                    t2 = time.perf_counter()

                    feats = extractor.extract_features(
                        det.landmarks if det.has_face else None,
                        frame.shape,
                        timestamp=time.time(),
                    )
                    t3 = time.perf_counter()

                    state, clf_res = hybrid.decide(feats)
                    t4 = time.perf_counter()

                    annotated = frame.copy()
                    if det.has_face:
                        annotated = visualizer.draw_landmarks(annotated, det.landmarks, draw_mesh=draw_mesh)
                    mirrored = cam.mirror_frame(annotated)
                    mirrored = visualizer.draw_state_banner(
                        mirrored, state, confidence=clf_res["hybrid_confidence"]
                    )
                    mirrored = visualizer.draw_telemetry(
                        mirrored, feats, fps=cam.get_fps(), classification_result=clf_res
                    )
                    _ = visualizer.draw_audio_status(mirrored, "AUDIO: BENCHMARK")
                    t5 = time.perf_counter()

                    timings["capture"].append((t1 - t0) * 1000.0)
                    timings["landmark"].append((t2 - t1) * 1000.0)
                    timings["feature"].append((t3 - t2) * 1000.0)
                    timings["classify"].append((t4 - t3) * 1000.0)
                    timings["render"].append((t5 - t4) * 1000.0)
                    timings["total"].append((t5 - t0) * 1000.0)
                    frames_processed += 1

        elif resolved_mode == "video":
            if cv2 is None or fd_mp is None:
                raise RuntimeError("Video benchmark requires both opencv-python (cv2) and mediapipe.")
            if video_path is None or not Path(video_path).exists():
                raise FileNotFoundError(f"Benchmark video not found: {video_path}")

            cap = cv2.VideoCapture(str(video_path))
            if not cap.isOpened():
                raise RuntimeError(f"Failed to open video file: {video_path}")
            extractor = FeatureExtractor()
            try:
                with FaceDetector() as detector:
                    while frames_processed < num_frames:
                        t0 = time.perf_counter()
                        ok, frame = cap.read()
                        t1 = time.perf_counter()
                        if not ok or frame is None:
                            cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
                            ok, frame = cap.read()
                            t1 = time.perf_counter()
                            if not ok or frame is None:
                                break

                        det = detector.detect_landmarks(frame)
                        t2 = time.perf_counter()

                        feats = extractor.extract_features(
                            det.landmarks if det.has_face else None,
                            frame.shape,
                            timestamp=time.time(),
                        )
                        t3 = time.perf_counter()

                        state, clf_res = hybrid.decide(feats)
                        t4 = time.perf_counter()

                        annotated = frame.copy()
                        if det.has_face:
                            annotated = visualizer.draw_landmarks(annotated, det.landmarks, draw_mesh=draw_mesh)
                        mirrored = VideoCamera.mirror_frame(annotated)
                        mirrored = visualizer.draw_state_banner(
                            mirrored, state, confidence=clf_res["hybrid_confidence"]
                        )
                        _ = visualizer.draw_telemetry(
                            mirrored, feats, fps=30.0, classification_result=clf_res
                        )
                        t5 = time.perf_counter()

                        timings["capture"].append((t1 - t0) * 1000.0)
                        timings["landmark"].append((t2 - t1) * 1000.0)
                        timings["feature"].append((t3 - t2) * 1000.0)
                        timings["classify"].append((t4 - t3) * 1000.0)
                        timings["render"].append((t5 - t4) * 1000.0)
                        timings["total"].append((t5 - t0) * 1000.0)
                        frames_processed += 1
            finally:
                cap.release()

        else:
            # Synthetic sequence benchmark (deterministic, hardware-independent)
            frame_shape = (app_config.camera.frame_height, app_config.camera.frame_width, 3)
            base_frame = np.zeros(frame_shape, dtype=np.uint8)
            scenarios = ["alert", "drowsy_eyes", "drowsy_yawn", "distracted_yaw", "missing"]
            landmark_bank = {s: build_synthetic_landmarks(s, frame_shape[:2]) for s in scenarios}

            if cv2 is None:
                notes.append("OpenCV (cv2) absent: HeadPoseEstimator mocked and cv2 draw calls bypassed.")
                mock_pose = MagicMock(spec=HeadPoseEstimator)

                def _pose_stub(lm, shape):
                    if lm is None:
                        return HeadPoseResult(valid=False)
                    nose_x = lm[1].x * shape[1]
                    yaw_val = 30.0 if abs(nose_x - shape[1] / 2.0) > 15.0 else 0.0
                    return HeadPoseResult(pitch=0.0, yaw=yaw_val, roll=0.0, valid=True)

                mock_pose.estimate_head_pose.side_effect = _pose_stub
                extractor = FeatureExtractor(head_pose_estimator=mock_pose)
            else:
                extractor = FeatureExtractor()

            if fd_mp is None:
                notes.append("MediaPipe absent: FaceDetector mocked with deterministic 478-pt landmarks.")

            for i in range(num_frames):
                scenario = scenarios[(i // 30) % len(scenarios)]
                lm = landmark_bank[scenario]

                t0 = time.perf_counter()
                frame = base_frame.copy()
                t1 = time.perf_counter()

                det = FaceDetectionResult(
                    has_face=(lm is not None),
                    landmarks=lm,
                    timestamp_ms=(i + 1) * 33,
                )
                t2 = time.perf_counter()

                feats = extractor.extract_features(
                    det.landmarks if det.has_face else None,
                    frame.shape,
                    timestamp=1700000000.0 + i * 0.033,
                )
                t3 = time.perf_counter()

                state, clf_res = hybrid.decide(feats)
                t4 = time.perf_counter()

                annotated = frame.copy()
                if det.has_face:
                    annotated = visualizer.draw_landmarks(annotated, det.landmarks, draw_mesh=draw_mesh)
                mirrored = VideoCamera.mirror_frame(annotated)
                mirrored = visualizer.draw_state_banner(
                    mirrored, state, confidence=clf_res["hybrid_confidence"]
                )
                mirrored = visualizer.draw_telemetry(
                    mirrored, feats, fps=30.0, classification_result=clf_res
                )
                _ = visualizer.draw_audio_status(mirrored, "AUDIO: BENCHMARK")
                t5 = time.perf_counter()

                timings["capture"].append((t1 - t0) * 1000.0)
                timings["landmark"].append((t2 - t1) * 1000.0)
                timings["feature"].append((t3 - t2) * 1000.0)
                timings["classify"].append((t4 - t3) * 1000.0)
                timings["render"].append((t5 - t4) * 1000.0)
                timings["total"].append((t5 - t0) * 1000.0)
                frames_processed += 1

        total_summary = _summarize_timings(timings["total"])
        mean_total = total_summary["mean_ms"]
        sustained_fps = round(1000.0 / mean_total, 2) if mean_total > 0 else 0.0

        return {
            "mode": resolved_mode,
            "hardware_used": hardware_used,
            "ml_enabled": predictor.is_loaded(),
            "frames_processed": frames_processed,
            "sustained_fps": sustained_fps,
            "stages": {name: _summarize_timings(vals) for name, vals in timings.items()},
            "notes": notes,
        }
    finally:
        temp_dir_ctx.cleanup()


def _make_feature(
    ts: float,
    ear: float = 0.32,
    mar: float = 0.20,
    pitch: float = 0.0,
    yaw: float = 0.0,
    roll: float = 0.0,
    face_detected: bool = True,
    valid: bool = True,
) -> DriverFeatures:
    return DriverFeatures(
        timestamp=ts,
        left_ear=ear,
        right_ear=ear,
        average_ear=ear,
        mar=mar,
        pitch=pitch,
        yaw=yaw,
        roll=roll,
        face_detected=face_detected,
        valid=valid,
        ear=ear,
    )


def run_threshold_validation(
    app_config: AppConfig = settings,
    with_ml: bool = False,
) -> Dict[str, Any]:
    """Validate config/settings.py thresholds against edge-case temporal sequences.

    Evaluates:
    - False-alarm rate (FAR) on baseline attentive, natural blinks, and brief face occlusion
    - Missed-detection rate (MDR) on prolonged eye closure, yawning, and head turns
    - State transition stability (spurious flickers in steady-state segments)
    - Optional held-out synthetic split accuracy/F1 when with_ml=True
    """
    th = app_config.thresholds
    temp_dir_ctx = tempfile.TemporaryDirectory()
    temp_dir = Path(temp_dir_ctx.name)

    try:
        ml_eval_metrics: Optional[Dict[str, Any]] = None
        if with_ml:
            model_path = _train_temp_ml_model(temp_dir)
            predictor = StatePredictor(model_path=model_path)
            eval_df = generate_synthetic_testing_data(n_samples=300, random_state=99)
            correct = 0
            for row in eval_df.itertuples(index=False):
                feats = _make_feature(
                    ts=float(row.timestamp),
                    ear=float(row.ear),
                    mar=float(row.mar),
                    pitch=float(row.pitch),
                    yaw=float(row.yaw),
                    roll=float(row.roll),
                )
                pred_state, _ = predictor.predict(feats)
                if pred_state.value == row.state:
                    correct += 1
            ml_eval_metrics = {
                "synthetic_val_samples": len(eval_df),
                "synthetic_val_accuracy": round(correct / max(1, len(eval_df)), 4),
            }
        else:
            predictor = StatePredictor(model_path=temp_dir / "absent_model.joblib")

        # Build documented scenario sequences with (features, expected_phase, expected_steady_state)
        ts = 1700001000.0
        scenarios: Dict[str, List[Tuple[DriverFeatures, str, Optional[DriverState]]]] = {}

        # 1. Attentive baseline (60 frames)
        scenarios["attentive_baseline"] = [
            (_make_feature(ts + i * 0.033), "alert_gt", DriverState.ALERT)
            for i in range(60)
        ]

        # 2. Natural blinks: two 5-frame blinks separated by 20 open frames (< ear_consec_frames=20)
        blink_seq = []
        for i in range(60):
            in_blink = (10 <= i < 15) or (35 <= i < 40)
            ear_val = max(0.10, th.ear_threshold - 0.09) if in_blink else 0.32
            blink_seq.append((_make_feature(ts + i * 0.033, ear=ear_val), "alert_gt", DriverState.ALERT))
        scenarios["natural_blinks"] = blink_seq

        # 3. Prolonged eye closure -> DROWSY -> recovery -> ALERT
        # Hysteresis window: 5 rule recovery frames + ~3 sliding-window safety-bias frames = 8 frames
        recovery_settle = 8
        ear_seq = []
        ear_onset_frames = th.ear_consec_frames
        ear_hold = ear_onset_frames + 15
        for i in range(10):
            ear_seq.append((_make_feature(ts + i * 0.033, ear=0.32), "alert_gt", DriverState.ALERT))
        for i in range(ear_hold):
            phase = "hazard_gt" if i >= ear_onset_frames - 1 else "transition"
            expected = DriverState.DROWSY if i >= ear_onset_frames - 1 else None
            ear_seq.append((_make_feature(ts + (10 + i) * 0.033, ear=0.16), phase, expected))
        for i in range(15):
            phase = "alert_gt" if i >= recovery_settle else "transition"
            expected = DriverState.ALERT if i >= recovery_settle else None
            ear_seq.append((_make_feature(ts + (10 + ear_hold + i) * 0.033, ear=0.32), phase, expected))
        scenarios["prolonged_eye_closure"] = ear_seq

        # 4. Sustained yawning -> DROWSY -> recovery -> ALERT
        yawn_seq = []
        mar_onset = th.mar_consec_frames
        mar_hold = mar_onset + 15
        for i in range(10):
            yawn_seq.append((_make_feature(ts + i * 0.033, mar=0.18), "alert_gt", DriverState.ALERT))
        for i in range(mar_hold):
            phase = "hazard_gt" if i >= mar_onset - 1 else "transition"
            expected = DriverState.DROWSY if i >= mar_onset - 1 else None
            yawn_seq.append((_make_feature(ts + (10 + i) * 0.033, mar=0.78), phase, expected))
        for i in range(15):
            phase = "alert_gt" if i >= recovery_settle else "transition"
            expected = DriverState.ALERT if i >= recovery_settle else None
            yawn_seq.append((_make_feature(ts + (10 + mar_hold + i) * 0.033, mar=0.18), phase, expected))
        scenarios["sustained_yawning"] = yawn_seq

        # 5. Sustained head turn -> DISTRACTED -> recovery -> ALERT
        turn_seq = []
        dist_onset = th.distraction_consec_frames
        dist_hold = dist_onset + 15
        for i in range(10):
            turn_seq.append((_make_feature(ts + i * 0.033, yaw=0.0), "alert_gt", DriverState.ALERT))
        for i in range(dist_hold):
            phase = "hazard_gt" if i >= dist_onset - 1 else "transition"
            expected = DriverState.DISTRACTED if i >= dist_onset - 1 else None
            turn_seq.append((_make_feature(ts + (10 + i) * 0.033, yaw=th.head_yaw_threshold + 12.0), phase, expected))
        for i in range(15):
            phase = "alert_gt" if i >= recovery_settle else "transition"
            expected = DriverState.ALERT if i >= recovery_settle else None
            turn_seq.append((_make_feature(ts + (10 + dist_hold + i) * 0.033, yaw=0.0), phase, expected))
        scenarios["head_turn_distraction"] = turn_seq

        # 6. Temporary face occlusion (12 missing frames < distraction_consec_frames=25)
        occ_seq = []
        for i in range(10):
            occ_seq.append((_make_feature(ts + i * 0.033), "alert_gt", DriverState.ALERT))
        for i in range(min(12, th.distraction_consec_frames - 1)):
            occ_seq.append(
                (_make_feature(ts + (10 + i) * 0.033, ear=0.0, mar=0.0, face_detected=False, valid=False),
                 "alert_gt",
                 DriverState.ALERT)
            )
        for i in range(15):
            occ_seq.append((_make_feature(ts + (22 + i) * 0.033), "alert_gt", DriverState.ALERT))
        scenarios["temporary_face_occlusion"] = occ_seq

        alert_gt_total = 0
        false_alarms = 0
        hazard_gt_total = 0
        missed_detections = 0
        spurious_flickers = 0
        scenario_results: Dict[str, Dict[str, Any]] = {}

        for name, seq in scenarios.items():
            engine = HybridDecisionEngine(
                rule_engine=TemporalRuleEngine(
                    ear_threshold=th.ear_threshold,
                    ear_consec_frames=th.ear_consec_frames,
                    mar_threshold=th.mar_threshold,
                    mar_consec_frames=th.mar_consec_frames,
                    head_pitch_threshold=th.head_pitch_threshold,
                    head_yaw_threshold=th.head_yaw_threshold,
                    head_roll_threshold=th.head_roll_threshold,
                    distraction_consec_frames=th.distraction_consec_frames,
                ),
                ml_predictor=predictor,
            )

            sc_false_alarms = 0
            sc_missed = 0
            sc_flickers = 0
            prev_steady_pred: Optional[DriverState] = None
            prev_steady_phase: Optional[str] = None

            for feats, phase, expected in seq:
                pred_state, _ = engine.decide(feats)

                if phase == "alert_gt":
                    alert_gt_total += 1
                    if pred_state != DriverState.ALERT:
                        false_alarms += 1
                        sc_false_alarms += 1
                elif phase == "hazard_gt":
                    hazard_gt_total += 1
                    if pred_state != expected:
                        missed_detections += 1
                        sc_missed += 1

                if phase in ("alert_gt", "hazard_gt"):
                    if prev_steady_phase == phase and prev_steady_pred != pred_state:
                        spurious_flickers += 1
                        sc_flickers += 1
                    prev_steady_pred = pred_state
                    prev_steady_phase = phase
                else:
                    prev_steady_pred = None
                    prev_steady_phase = None

            scenario_results[name] = {
                "frames": len(seq),
                "false_alarms": sc_false_alarms,
                "missed_detections": sc_missed,
                "spurious_flickers": sc_flickers,
            }

        far = round((false_alarms / max(1, alert_gt_total)) * 100.0, 2)
        mdr = round((missed_detections / max(1, hazard_gt_total)) * 100.0, 2)

        return {
            "thresholds_verified": {
                "ear_threshold": th.ear_threshold,
                "ear_consec_frames": th.ear_consec_frames,
                "mar_threshold": th.mar_threshold,
                "mar_consec_frames": th.mar_consec_frames,
                "head_pitch_threshold": th.head_pitch_threshold,
                "head_yaw_threshold": th.head_yaw_threshold,
                "head_roll_threshold": th.head_roll_threshold,
                "distraction_consec_frames": th.distraction_consec_frames,
            },
            "alert_gt_frames": alert_gt_total,
            "hazard_gt_frames": hazard_gt_total,
            "false_alarms": false_alarms,
            "missed_detections": missed_detections,
            "false_alarm_rate_pct": far,
            "missed_detection_rate_pct": mdr,
            "spurious_flickers": spurious_flickers,
            "scenarios": scenario_results,
            "ml_validation": ml_eval_metrics,
        }
    finally:
        temp_dir_ctx.cleanup()


def format_benchmark_report(latency_report: Dict[str, Any], validation_report: Dict[str, Any]) -> str:
    """Format benchmark & validation metrics as a concise human-readable console report."""
    lines = [
        "=================================================================",
        "Driver Fatigue & Distraction System - Phase 7 Benchmark Report",
        "=================================================================",
        f"Benchmark Mode : {latency_report['mode']} (Hardware Used: {latency_report['hardware_used']})",
        f"ML Fusion      : {'ENABLED' if latency_report['ml_enabled'] else 'OFFLINE (Rule Fallback)'}",
        f"Frames Profiled: {latency_report['frames_processed']}",
        f"Sustained FPS  : {latency_report['sustained_fps']:.2f} FPS",
        "",
        "Per-Frame Latency Breakdown (ms):",
    ]
    for stage in ("capture", "landmark", "feature", "classify", "render", "total"):
        st = latency_report["stages"][stage]
        lines.append(
            f"  - {stage:<9}: mean={st['mean_ms']:6.3f} ms | "
            f"p50={st['p50_ms']:6.3f} ms | p95={st['p95_ms']:6.3f} ms | max={st['max_ms']:6.3f} ms"
        )
    if latency_report.get("notes"):
        lines.append("")
        lines.append("Environment Notes:")
        for note in latency_report["notes"]:
            lines.append(f"  * {note}")

    lines.extend([
        "",
        "Threshold & Edge-Case Validation (Synthetic Sequences vs config/settings.py):",
        f"  - Alert GT Frames     : {validation_report['alert_gt_frames']}",
        f"  - Hazard GT Frames    : {validation_report['hazard_gt_frames']}",
        f"  - False-Alarm Rate    : {validation_report['false_alarm_rate_pct']:.2f}% ({validation_report['false_alarms']} frames)",
        f"  - Missed-Detect Rate  : {validation_report['missed_detection_rate_pct']:.2f}% ({validation_report['missed_detections']} frames)",
        f"  - Spurious Flickers   : {validation_report['spurious_flickers']}",
    ])
    if validation_report.get("ml_validation"):
        ml_v = validation_report["ml_validation"]
        lines.append(
            f"  - Synthetic ML Val Acc: {ml_v['synthetic_val_accuracy']*100:.2f}% "
            f"({ml_v['synthetic_val_samples']} synthetic samples)"
        )
    lines.append("=================================================================")
    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    """CLI entry point for Phase 7 benchmarking and threshold validation."""
    parser = argparse.ArgumentParser(
        description="Benchmark end-to-end latency, FPS, and threshold stability."
    )
    parser.add_argument(
        "--mode",
        choices=["auto", "webcam", "video", "synthetic"],
        default="auto",
        help="Input source mode for latency benchmark (default: auto)",
    )
    parser.add_argument("--frames", type=int, default=300, help="Number of frames to benchmark")
    parser.add_argument("--camera", type=int, default=settings.camera.camera_index, help="Webcam index")
    parser.add_argument("--video", type=Path, default=None, help="Path to recorded test video")
    parser.add_argument("--with-ml", action="store_true", help="Benchmark with ML fusion enabled")
    parser.add_argument("--draw-mesh", action="store_true", help="Include 468-pt mesh rendering")
    parser.add_argument("--json-out", type=Path, default=None, help="Optional JSON report path")
    args = parser.parse_args(argv)

    latency_report = run_latency_benchmark(
        num_frames=max(1, args.frames),
        mode=args.mode,
        camera_index=args.camera,
        video_path=args.video,
        with_ml=args.with_ml,
        draw_mesh=args.draw_mesh,
    )
    validation_report = run_threshold_validation(with_ml=args.with_ml)
    print(format_benchmark_report(latency_report, validation_report))

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        payload = {"latency": latency_report, "validation": validation_report}
        args.json_out.write_text(json.dumps(payload, indent=2), encoding="utf-8")
        print(f"Benchmark JSON saved to: {args.json_out}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
