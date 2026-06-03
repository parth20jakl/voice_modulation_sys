from __future__ import annotations

import math
import os
from dataclasses import dataclass

import cv2
import mediapipe as mp
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

WRIST = 0
THUMB_TIP = 4
INDEX_MCP = 5
INDEX_TIP = 8
MIDDLE_MCP = 9
MIDDLE_TIP = 12
RING_MCP = 13
RING_TIP = 16
PINKY_MCP = 17
PINKY_TIP = 20

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hand_landmarker.task")

HAND_CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),
    (0, 5), (5, 6), (6, 7), (7, 8),
    (0, 9), (9, 10), (10, 11), (11, 12),
    (0, 13), (13, 14), (14, 15), (15, 16),
    (0, 17), (17, 18), (18, 19), (19, 20),
    (5, 9), (9, 13), (13, 17),
]


@dataclass
class GestureParams:
    pitch_semitones: float = 0.0
    speed_ratio: float = 1.0
    tone_norm: float = 0.5
    volume_norm: float = 1.0
    reverb_norm: float = 0.0
    echo_norm: float = 0.0
    drive_norm: float = 0.0
    pan_norm: float = 0.5
    confidence: float = 0.0
    gesture_label: str = "idle"


class Smoother:
    def __init__(self, alpha: float = 0.18) -> None:
        self.alpha = alpha
        self._state: dict[str, float] = {}

    def update(self, params: GestureParams) -> GestureParams:
        for field_name in (
            "pitch_semitones",
            "speed_ratio",
            "tone_norm",
            "volume_norm",
            "reverb_norm",
            "echo_norm",
            "drive_norm",
            "pan_norm",
        ):
            raw = getattr(params, field_name)
            previous = self._state.get(field_name, raw)
            value = previous + self.alpha * (raw - previous)
            self._state[field_name] = value
            setattr(params, field_name, value)
        return params


def _distance(point_a, point_b) -> float:
    return math.hypot(point_a.x - point_b.x, point_a.y - point_b.y)


def _clamp(value: float, low: float = 0.0, high: float = 1.0) -> float:
    return max(low, min(high, value))


class GestureTracker:
    def __init__(
        self,
        max_hands: int = 1,
        detection_confidence: float = 0.65,
        tracking_confidence: float = 0.65,
        smooth_alpha: float = 0.18,
    ) -> None:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Missing hand model: {MODEL_PATH}")

        options = mp_vision.HandLandmarkerOptions(
            base_options=mp_python.BaseOptions(model_asset_path=MODEL_PATH),
            running_mode=mp_vision.RunningMode.IMAGE,
            num_hands=max_hands,
            min_hand_detection_confidence=detection_confidence,
            min_hand_presence_confidence=0.6,
            min_tracking_confidence=tracking_confidence,
        )

        self._detector = mp_vision.HandLandmarker.create_from_options(options)
        self._smoother = Smoother(alpha=smooth_alpha)

    def process_frame(self, frame: np.ndarray) -> tuple[np.ndarray, GestureParams]:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=np.asarray(rgb))
        result = self._detector.detect(mp_image)
        params = GestureParams()
        canvas = frame.copy()

        if result.hand_landmarks:
            landmarks = result.hand_landmarks[0]
            params = self._map_landmarks(landmarks)
            if result.handedness:
                params.confidence = result.handedness[0][0].score
            self._draw(canvas, landmarks, params)
        else:
            cv2.putText(
                canvas,
                "Show one hand to begin control",
                (20, 35),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.8,
                (0, 180, 255),
                2,
            )

        return canvas, self._smoother.update(params)

    def release(self) -> None:
        self._detector.close()

    def _map_landmarks(self, landmarks) -> GestureParams:
        wrist = landmarks[WRIST]
        thumb_tip = landmarks[THUMB_TIP]
        index_tip = landmarks[INDEX_TIP]
        middle_tip = landmarks[MIDDLE_TIP]
        ring_tip = landmarks[RING_TIP]
        pinky_tip = landmarks[PINKY_TIP]
        index_mcp = landmarks[INDEX_MCP]
        middle_mcp = landmarks[MIDDLE_MCP]
        ring_mcp = landmarks[RING_MCP]
        pinky_mcp = landmarks[PINKY_MCP]

        palm_width = _clamp(_distance(index_mcp, pinky_mcp) / 0.35)
        pinch = _clamp(_distance(thumb_tip, index_tip) / 0.25)
        middle_lift = _clamp((_distance(middle_tip, middle_mcp) - 0.04) / 0.20)
        ring_lift = _clamp((_distance(ring_tip, ring_mcp) - 0.04) / 0.20)
        pinky_lift = _clamp((_distance(pinky_tip, pinky_mcp) - 0.04) / 0.20)

        pitch = (0.5 - _clamp(index_tip.y)) * 24.0
        speed = 0.7 + (palm_width * 1.0)
        tone = _clamp(1.0 - index_tip.x)
        volume = 0.3 + (pinch * 1.5)
        reverb = middle_lift
        echo = ring_lift
        drive = pinky_lift
        pan = _clamp(wrist.x)

        if pinch < 0.18:
            label = "pinch-volume"
        elif palm_width > 0.85:
            label = "open-speed"
        elif drive > 0.75:
            label = "pinky-drive"
        else:
            label = "gesture-mix"

        return GestureParams(
            pitch_semitones=pitch,
            speed_ratio=speed,
            tone_norm=tone,
            volume_norm=volume,
            reverb_norm=reverb,
            echo_norm=echo,
            drive_norm=drive,
            pan_norm=pan,
            gesture_label=label,
        )

    def _draw(self, frame: np.ndarray, landmarks, params: GestureParams) -> None:
        height, width = frame.shape[:2]
        for start, end in HAND_CONNECTIONS:
            point_a = landmarks[start]
            point_b = landmarks[end]
            cv2.line(
                frame,
                (int(point_a.x * width), int(point_a.y * height)),
                (int(point_b.x * width), int(point_b.y * height)),
                (0, 210, 140),
                2,
            )

        for index, point in enumerate(landmarks):
            x_pos = int(point.x * width)
            y_pos = int(point.y * height)
            color = (0, 200, 255) if index in (INDEX_TIP, MIDDLE_TIP, RING_TIP, PINKY_TIP) else (255, 200, 0)
            cv2.circle(frame, (x_pos, y_pos), 5, color, -1)

        lines = [
            f"Gesture: {params.gesture_label}",
            f"Pitch: {params.pitch_semitones:+.1f} st",
            f"Speed: {params.speed_ratio:.2f}x",
            f"Volume: {params.volume_norm:.2f}",
            f"Tone: {params.tone_norm:.2f}",
            f"Reverb: {params.reverb_norm:.2f}",
            f"Echo: {params.echo_norm:.2f}",
            f"Drive: {params.drive_norm:.2f}",
            f"Pan: {params.pan_norm:.2f}",
        ]
        for idx, line in enumerate(lines):
            cv2.putText(
                frame,
                line,
                (20, 30 + (idx * 24)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.65,
                (255, 255, 255),
                2,
            )
