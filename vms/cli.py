from __future__ import annotations

import argparse

import cv2
import sounddevice as sd

from vms.audio_engine import AudioEngine, AudioParams
from vms.gesture_tracker import GestureTracker


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Gesture-controlled voice and music modulation system")
    parser.add_argument("--camera", type=int, default=0, help="Camera index")
    parser.add_argument("--input-device", type=int, default=None, help="Audio input device id")
    parser.add_argument("--output-device", type=int, default=None, help="Audio output device id")
    parser.add_argument("--list-devices", action="store_true", help="Print available audio devices and exit")
    return parser


def select_devices(input_device: int | None, output_device: int | None) -> tuple[int | None, int | None]:
    devices = sd.query_devices()
    selected_input = input_device
    selected_output = output_device

    if selected_input is None:
        for index, device in enumerate(devices):
            if device["max_input_channels"] > 0 and "stereo mix" in device["name"].lower():
                selected_input = index
                break

    default_input, default_output = sd.default.device
    if selected_input is None and default_input is not None and default_input >= 0:
        selected_input = int(default_input)
    if selected_output is None and default_output is not None and default_output >= 0:
        selected_output = int(default_output)

    return selected_input, selected_output


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()

    if args.list_devices:
        AudioEngine.list_devices()
        return 0

    input_device, output_device = select_devices(args.input_device, args.output_device)
    tracker = GestureTracker()
    engine = AudioEngine(
        input_device=input_device,
        output_device=output_device,
    )
    cap = cv2.VideoCapture(args.camera)

    if not cap.isOpened():
        raise RuntimeError("Could not open the camera. Check --camera or webcam permissions.")

    engine.start()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                raise RuntimeError("Failed to read a frame from the camera.")

            frame = cv2.flip(frame, 1)
            overlay, gesture = tracker.process_frame(frame)
            engine.set_params(
                AudioParams(
                    pitch_semitones=gesture.pitch_semitones,
                    speed_ratio=gesture.speed_ratio,
                    tone_norm=gesture.tone_norm,
                    volume_norm=gesture.volume_norm,
                    reverb_norm=gesture.reverb_norm,
                    echo_norm=gesture.echo_norm,
                    drive_norm=gesture.drive_norm,
                    pan_norm=gesture.pan_norm,
                )
            )

            cv2.putText(
                overlay,
                f"Input device: {input_device}  Output device: {output_device}",
                (20, overlay.shape[0] - 48),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
            )
            cv2.putText(
                overlay,
                "ESC: quit  |  Best results: Stereo Mix / VB-Cable / loopback input",
                (20, overlay.shape[0] - 20),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 255, 0),
                2,
            )
            cv2.imshow("Voice Modulation System", overlay)

            key = cv2.waitKey(1) & 0xFF
            if key == 27:
                break
    finally:
        cap.release()
        cv2.destroyAllWindows()
        tracker.release()
        engine.stop()

    return 0
