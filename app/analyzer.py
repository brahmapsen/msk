from __future__ import annotations

from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any
import math

import cv2
import mediapipe as mp
import numpy as np

from .geometry import Point, angle_degrees, absolute_segment_tilt_from_vertical
from .video import fit_dimensions, open_browser_writer


@dataclass
class FrameMetrics:
    time_seconds: float
    left_knee_angle: float
    right_knee_angle: float
    left_hip_angle: float
    right_hip_angle: float
    trunk_tilt: float
    pose_confidence: float


@dataclass
class AnalysisSummary:
    exercise: str
    view: str
    repetitions: int
    duration_seconds: float
    valid_pose_frame_percent: float
    average_depth_angle: float | None
    average_knee_asymmetry_degrees: float | None
    maximum_knee_asymmetry_degrees: float | None
    average_trunk_tilt_degrees: float | None
    flags: list[str]
    disclaimer: str


class SquatAnalyzer:
    """
    Rule-based squat analyzer.

    This is deliberately interpretable for an MVP. A later model can consume
    landmark sequences while preserving these metrics for explainability.
    """

    DOWN_THRESHOLD = 115.0
    UP_THRESHOLD = 160.0
    MIN_VISIBILITY = 0.55
    MAX_ANALYSIS_DIM = 720

    def __init__(self) -> None:
        self.mp_pose = mp.solutions.pose
        self.mp_drawing = mp.solutions.drawing_utils

    @staticmethod
    def _point(landmarks: Any, index: int) -> Point:
        lm = landmarks[index]
        return Point(lm.x, lm.y, lm.z, getattr(lm, "visibility", 1.0))

    @staticmethod
    def _finite(values: list[float]) -> list[float]:
        return [v for v in values if v is not None and math.isfinite(v)]

    def analyze(self, input_path: str | Path, output_path: str | Path, view: str = "front") -> dict[str, Any]:
        input_path = str(input_path)
        output_path = str(output_path)

        capture = cv2.VideoCapture(input_path)
        if not capture.isOpened():
            raise ValueError("OpenCV could not open the uploaded video.")

        fps = capture.get(cv2.CAP_PROP_FPS)
        if not fps or fps <= 0:
            fps = 30.0

        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        frame_count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        duration = frame_count / fps if frame_count else 0.0

        out_width, out_height = fit_dimensions(width, height, self.MAX_ANALYSIS_DIM)
        resize = (out_width, out_height) != (width, height)

        try:
            writer = open_browser_writer(output_path, fps, (out_width, out_height))
        except ValueError:
            capture.release()
            raise

        metrics: list[FrameMetrics] = []
        valid_frames = 0
        total_frames = 0
        reps = 0
        phase = "up"

        with self.mp_pose.Pose(
            static_image_mode=False,
            model_complexity=1,
            smooth_landmarks=True,
            enable_segmentation=False,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as pose:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break

                if resize:
                    frame = cv2.resize(
                        frame, (out_width, out_height), interpolation=cv2.INTER_AREA
                    )

                total_frames += 1
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                result = pose.process(rgb)

                if result.pose_landmarks:
                    lm = result.pose_landmarks.landmark
                    required = [
                        self.mp_pose.PoseLandmark.LEFT_SHOULDER.value,
                        self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value,
                        self.mp_pose.PoseLandmark.LEFT_HIP.value,
                        self.mp_pose.PoseLandmark.RIGHT_HIP.value,
                        self.mp_pose.PoseLandmark.LEFT_KNEE.value,
                        self.mp_pose.PoseLandmark.RIGHT_KNEE.value,
                        self.mp_pose.PoseLandmark.LEFT_ANKLE.value,
                        self.mp_pose.PoseLandmark.RIGHT_ANKLE.value,
                    ]
                    confidence = float(np.mean([lm[i].visibility for i in required]))

                    if confidence >= self.MIN_VISIBILITY:
                        valid_frames += 1
                        ls = self._point(lm, self.mp_pose.PoseLandmark.LEFT_SHOULDER.value)
                        rs = self._point(lm, self.mp_pose.PoseLandmark.RIGHT_SHOULDER.value)
                        lh = self._point(lm, self.mp_pose.PoseLandmark.LEFT_HIP.value)
                        rh = self._point(lm, self.mp_pose.PoseLandmark.RIGHT_HIP.value)
                        lk = self._point(lm, self.mp_pose.PoseLandmark.LEFT_KNEE.value)
                        rk = self._point(lm, self.mp_pose.PoseLandmark.RIGHT_KNEE.value)
                        la = self._point(lm, self.mp_pose.PoseLandmark.LEFT_ANKLE.value)
                        ra = self._point(lm, self.mp_pose.PoseLandmark.RIGHT_ANKLE.value)

                        left_knee = angle_degrees(lh, lk, la)
                        right_knee = angle_degrees(rh, rk, ra)
                        left_hip = angle_degrees(ls, lh, lk)
                        right_hip = angle_degrees(rs, rh, rk)

                        shoulder_mid = Point((ls.x + rs.x) / 2, (ls.y + rs.y) / 2)
                        hip_mid = Point((lh.x + rh.x) / 2, (lh.y + rh.y) / 2)
                        trunk_tilt = absolute_segment_tilt_from_vertical(shoulder_mid, hip_mid)

                        knee_mean = float(np.mean([left_knee, right_knee]))
                        if phase == "up" and knee_mean < self.DOWN_THRESHOLD:
                            phase = "down"
                        elif phase == "down" and knee_mean > self.UP_THRESHOLD:
                            reps += 1
                            phase = "up"

                        metric = FrameMetrics(
                            time_seconds=(total_frames - 1) / fps,
                            left_knee_angle=round(left_knee, 2),
                            right_knee_angle=round(right_knee, 2),
                            left_hip_angle=round(left_hip, 2),
                            right_hip_angle=round(right_hip, 2),
                            trunk_tilt=round(trunk_tilt, 2),
                            pose_confidence=round(confidence, 3),
                        )
                        metrics.append(metric)

                        self.mp_drawing.draw_landmarks(
                            frame,
                            result.pose_landmarks,
                            self.mp_pose.POSE_CONNECTIONS,
                        )
                        cv2.putText(
                            frame,
                            f"Reps: {reps}  Knee: {knee_mean:.0f} deg  Phase: {phase}",
                            (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.putText(
                            frame,
                            f"Asymmetry: {abs(left_knee-right_knee):.1f} deg  Trunk: {trunk_tilt:.1f} deg",
                            (20, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.65,
                            (255, 255, 255),
                            2,
                            cv2.LINE_AA,
                        )
                    else:
                        cv2.putText(
                            frame,
                            "Low landmark visibility",
                            (20, 35),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            (255, 255, 255),
                            2,
                        )
                else:
                    cv2.putText(
                        frame,
                        "Pose not detected",
                        (20, 35),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        (255, 255, 255),
                        2,
                    )

                writer.write(frame)

        capture.release()
        writer.release()

        left_knees = self._finite([m.left_knee_angle for m in metrics])
        right_knees = self._finite([m.right_knee_angle for m in metrics])
        trunk = self._finite([m.trunk_tilt for m in metrics])
        asym = [
            abs(l - r)
            for l, r in zip(left_knees, right_knees)
            if math.isfinite(l) and math.isfinite(r)
        ]
        depth = [
            (l + r) / 2
            for l, r in zip(left_knees, right_knees)
            if (l + r) / 2 < self.DOWN_THRESHOLD
        ]

        valid_percent = 100.0 * valid_frames / max(total_frames, 1)
        avg_asym = float(np.mean(asym)) if asym else None
        max_asym = float(np.max(asym)) if asym else None
        avg_depth = float(np.mean(depth)) if depth else None
        avg_trunk = float(np.mean(trunk)) if trunk else None

        flags: list[str] = []
        if valid_percent < 70:
            flags.append("Low pose coverage: repeat recording with the full body visible and better lighting.")
        if reps == 0:
            flags.append("No complete repetition crossed the prototype's depth and standing thresholds.")
        if avg_asym is not None and avg_asym > 12:
            flags.append("Notable left/right knee-angle difference was observed; review the recording with a qualified coach or clinician.")
        if max_asym is not None and max_asym > 20:
            flags.append("A large peak knee-angle difference occurred during at least one frame.")
        if view == "side" and avg_trunk is not None and avg_trunk > 35:
            flags.append("The estimated trunk angle was relatively large; verify camera placement and review technique.")
        if not flags:
            flags.append("No prototype rule threshold was exceeded. This does not rule out movement impairment or injury.")

        summary = AnalysisSummary(
            exercise="squat",
            view=view,
            repetitions=reps,
            duration_seconds=round(duration, 2),
            valid_pose_frame_percent=round(valid_percent, 1),
            average_depth_angle=round(avg_depth, 1) if avg_depth is not None else None,
            average_knee_asymmetry_degrees=round(avg_asym, 1) if avg_asym is not None else None,
            maximum_knee_asymmetry_degrees=round(max_asym, 1) if max_asym is not None else None,
            average_trunk_tilt_degrees=round(avg_trunk, 1) if avg_trunk is not None else None,
            flags=flags,
            disclaimer=(
                "Prototype coaching output only. It is not a diagnosis, treatment recommendation, "
                "medical device result, or substitute for evaluation by a licensed professional."
            ),
        )

        return {
            "summary": asdict(summary),
            "frames": [asdict(m) for m in metrics],
            "annotated_video_path": output_path,
        }
