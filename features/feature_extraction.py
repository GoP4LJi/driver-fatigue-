"""Feature extraction and representation module.

Aggregates individual physiological measurements (Eye Aspect Ratio, Mouth Aspect Ratio)
and 3D head orientation angles (Pitch, Yaw, Roll) into structured feature vectors
used by both the rule-based decision engine and future machine learning classification models.
"""

from dataclasses import asdict, dataclass
import time
from typing import Any, Dict, List, Optional, Tuple
import numpy as np

from detection.eye_detection import EyeDetectionResult, EyeDetector
from detection.head_pose import HeadPoseEstimator, HeadPoseResult
from detection.mouth_detection import MouthDetectionResult, MouthDetector


@dataclass
class DriverFeatures:
    """Structured feature vector representing driver state at a discrete frame.

    Attributes:
        timestamp (float): Epoch timestamp in seconds when the frame was processed.
        left_ear (float): Left Eye Aspect Ratio.
        right_ear (float): Right Eye Aspect Ratio.
        average_ear (float): Bilateral mean Eye Aspect Ratio.
        mar (float): Mouth Aspect Ratio (vertical opening / horizontal width).
        pitch (float): Head pitch angle in degrees (positive = nodding down, negative = up).
        yaw (float): Head yaw angle in degrees (positive = turning right, negative = left).
        roll (float): Head roll angle in degrees (positive = tilting clockwise).
        face_detected (bool): True if driver's face was detected in this frame.
        valid (bool): True if all physiological features were calculated successfully.
        ear (float): Alias for average_ear for model ingestion and backward compatibility.
    """
    timestamp: float = 0.0
    left_ear: float = 0.0
    right_ear: float = 0.0
    average_ear: float = 0.0
    mar: float = 0.0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    face_detected: bool = False
    valid: bool = False
    ear: float = 0.0

    def __post_init__(self) -> None:
        """Synchronize ear and average_ear aliases."""
        if self.ear == 0.0 and self.average_ear != 0.0:
            self.ear = self.average_ear
        elif self.average_ear == 0.0 and self.ear != 0.0:
            self.average_ear = self.ear

    def to_dict(self) -> Dict[str, Any]:
        """Convert features dataclass to a dictionary."""
        return asdict(self)

    def to_array(self, feature_order: Optional[List[str]] = None) -> np.ndarray:
        """Convert features to an ordered 1D NumPy array for ML model inference.

        Args:
            feature_order: List of attribute names defining vector order.
                Defaults to ['ear', 'mar', 'pitch', 'yaw', 'roll'].

        Returns:
            np.ndarray: 1D array of ordered feature values (float32).
        """
        if feature_order is None:
            feature_order = ["ear", "mar", "pitch", "yaw", "roll"]
        return np.array([getattr(self, k) for k in feature_order], dtype=np.float32)


class FeatureExtractor:
    """Coordinates eye, mouth, and head pose sub-modules to produce DriverFeatures."""

    def __init__(
        self,
        eye_detector: Optional[EyeDetector] = None,
        mouth_detector: Optional[MouthDetector] = None,
        head_pose_estimator: Optional[HeadPoseEstimator] = None,
    ) -> None:
        """Initialize feature extraction pipeline sub-detectors.

        Args:
            eye_detector: Optional pre-configured EyeDetector instance.
            mouth_detector: Optional pre-configured MouthDetector instance.
            head_pose_estimator: Optional pre-configured HeadPoseEstimator instance.
        """
        self.eye_detector = eye_detector if eye_detector is not None else EyeDetector()
        self.mouth_detector = mouth_detector if mouth_detector is not None else MouthDetector()
        self.head_pose_estimator = (
            head_pose_estimator if head_pose_estimator is not None else HeadPoseEstimator()
        )

    def extract_features(
        self,
        landmarks: Any,
        frame_shape: Tuple[int, int],
        timestamp: Optional[float] = None,
    ) -> DriverFeatures:
        """Extract all physiological and pose features from detected facial landmarks.

        Args:
            landmarks: MediaPipe NormalizedLandmarkList, list of landmarks, or None.
            frame_shape: Height and width of the unmirrored camera frame (H, W).
            timestamp: Optional timestamp; defaults to current time.time().

        Returns:
            DriverFeatures: Populated dataclass containing all computed metrics.
        """
        ts = float(timestamp if timestamp is not None else time.time())

        # Handle missing-face conditions
        if landmarks is None:
            return DriverFeatures(
                timestamp=ts,
                face_detected=False,
                valid=False,
            )

        landmark_list = getattr(landmarks, "landmark", landmarks)
        if not hasattr(landmark_list, "__getitem__") or len(landmark_list) < 468:
            return DriverFeatures(
                timestamp=ts,
                face_detected=False,
                valid=False,
            )

        # 1. Calculate Eye Aspect Ratio (EAR)
        eye_res: EyeDetectionResult = self.eye_detector.detect_eyes(landmarks, frame_shape)

        # 2. Calculate Mouth Aspect Ratio (MAR)
        mouth_res: MouthDetectionResult = self.mouth_detector.detect_mouth(landmarks, frame_shape)

        # 3. Estimate Head Pose (Pitch, Yaw, Roll)
        pose_res: HeadPoseResult = self.head_pose_estimator.estimate_head_pose(landmarks, frame_shape)

        # Valid only if all sub-detector computations completed successfully
        is_valid = bool(eye_res.valid and mouth_res.valid and pose_res.valid)

        return DriverFeatures(
            timestamp=ts,
            left_ear=eye_res.left_ear,
            right_ear=eye_res.right_ear,
            average_ear=eye_res.average_ear,
            mar=mouth_res.mar,
            pitch=pose_res.pitch,
            yaw=pose_res.yaw,
            roll=pose_res.roll,
            face_detected=True,
            valid=is_valid,
            ear=eye_res.average_ear,
        )


class FeatureSmoother:
    """Applies Exponential Moving Average (EMA) smoothing to real-time DriverFeatures.

    Suppresses single-frame MediaPipe landmark jitter and solvePnP noise while preserving
    blink and head-movement responsiveness. Resets automatically on face loss.
    """

    def __init__(
        self,
        alpha_ear_mar: float = 0.55,
        alpha_pose: float = 0.40,
    ) -> None:
        self.alpha_ear_mar = float(np.clip(alpha_ear_mar, 0.05, 1.0))
        self.alpha_pose = float(np.clip(alpha_pose, 0.05, 1.0))
        self._state: Optional[Dict[str, float]] = None

    def smooth(self, features: DriverFeatures) -> DriverFeatures:
        """Return an EMA-smoothed copy of features, resetting on missing/invalid frames."""
        if features is None or not features.face_detected or not features.valid:
            self.reset()
            return features

        if self._state is None:
            self._state = {
                "left_ear": float(features.left_ear),
                "right_ear": float(features.right_ear),
                "average_ear": float(features.average_ear),
                "mar": float(features.mar),
                "pitch": float(features.pitch),
                "yaw": float(features.yaw),
                "roll": float(features.roll),
            }
        else:
            a_em = self.alpha_ear_mar
            a_p = self.alpha_pose
            self._state["left_ear"] = a_em * float(features.left_ear) + (1.0 - a_em) * self._state["left_ear"]
            self._state["right_ear"] = a_em * float(features.right_ear) + (1.0 - a_em) * self._state["right_ear"]
            self._state["average_ear"] = a_em * float(features.average_ear) + (1.0 - a_em) * self._state["average_ear"]
            self._state["mar"] = a_em * float(features.mar) + (1.0 - a_em) * self._state["mar"]
            self._state["pitch"] = a_p * float(features.pitch) + (1.0 - a_p) * self._state["pitch"]
            self._state["yaw"] = a_p * float(features.yaw) + (1.0 - a_p) * self._state["yaw"]
            self._state["roll"] = a_p * float(features.roll) + (1.0 - a_p) * self._state["roll"]

        return DriverFeatures(
            timestamp=features.timestamp,
            left_ear=self._state["left_ear"],
            right_ear=self._state["right_ear"],
            average_ear=self._state["average_ear"],
            mar=self._state["mar"],
            pitch=self._state["pitch"],
            yaw=self._state["yaw"],
            roll=self._state["roll"],
            face_detected=True,
            valid=True,
            ear=self._state["average_ear"],
        )

    def reset(self) -> None:
        """Clear internal EMA filter state."""
        self._state = None


class BaselineCalibrator:
    """Calibrates neutral head-pose camera offset and open-eye EAR baseline per driver.

    Collects a short warm-up window of attentive frames at startup (or on manual
    recalibration) to compensate for camera mounting angle (e.g. laptop webcam below
    eye level) and individual eye aperture differences (e.g. glasses).
    """

    def __init__(
        self,
        warmup_frames: int = 25,
        max_pose_offset: float = 15.0,
        ear_ratio: float = 0.72,
    ) -> None:
        self.warmup_frames = max(5, int(warmup_frames))
        self.max_pose_offset = abs(float(max_pose_offset))
        self.ear_ratio = float(ear_ratio)

        self._samples: List[Tuple[float, float, float, float]] = []
        self.calibrated: bool = False
        self.pitch_offset: float = 0.0
        self.yaw_offset: float = 0.0
        self.roll_offset: float = 0.0
        self.ear_baseline: float = 0.0

    @property
    def progress(self) -> float:
        """Return calibration completion ratio in [0.0, 1.0]."""
        if self.calibrated:
            return 1.0
        return min(1.0, len(self._samples) / float(self.warmup_frames))

    def reset(self) -> None:
        """Reset calibration buffers and offsets to restart baseline capture."""
        self._samples.clear()
        self.calibrated = False
        self.pitch_offset = 0.0
        self.yaw_offset = 0.0
        self.roll_offset = 0.0
        self.ear_baseline = 0.0

    def update(self, features: DriverFeatures) -> DriverFeatures:
        """Record warm-up baseline samples and return pose-normalized DriverFeatures."""
        if features is None or not features.face_detected or not features.valid:
            return features

        if not self.calibrated:
            ear_val = features.average_ear if features.average_ear > 0 else features.ear
            # Only sample plausibly attentive frames so blinks/yawns/turns don't skew baseline
            if (
                ear_val >= 0.18
                and features.mar < 0.50
                and abs(features.pitch) <= 28.0
                and abs(features.yaw) <= 28.0
                and abs(features.roll) <= 22.0
            ):
                self._samples.append((
                    float(features.pitch),
                    float(features.yaw),
                    float(features.roll),
                    float(ear_val),
                ))

            if len(self._samples) >= self.warmup_frames:
                arr = np.array(self._samples, dtype=np.float64)
                med_p, med_y, med_r, med_ear = np.median(arr, axis=0)
                self.pitch_offset = float(np.clip(med_p, -self.max_pose_offset, self.max_pose_offset))
                self.yaw_offset = float(np.clip(med_y, -self.max_pose_offset, self.max_pose_offset))
                self.roll_offset = float(np.clip(med_r, -self.max_pose_offset, self.max_pose_offset))
                self.ear_baseline = float(med_ear)
                self.calibrated = True

        if not self.calibrated:
            return features

        def _norm(angle: float) -> float:
            return ((angle + 180.0) % 360.0) - 180.0

        return DriverFeatures(
            timestamp=features.timestamp,
            left_ear=features.left_ear,
            right_ear=features.right_ear,
            average_ear=features.average_ear,
            mar=features.mar,
            pitch=_norm(float(features.pitch) - self.pitch_offset),
            yaw=_norm(float(features.yaw) - self.yaw_offset),
            roll=_norm(float(features.roll) - self.roll_offset),
            face_detected=True,
            valid=True,
            ear=features.average_ear,
        )

    def recommended_ear_threshold(self) -> Optional[float]:
        """Return driver-adapted EAR threshold once calibrated, or None during warm-up."""
        if not self.calibrated or self.ear_baseline <= 0.0:
            return None
        return round(float(np.clip(self.ear_baseline * self.ear_ratio, 0.17, 0.24)), 3)
