from __future__ import annotations

import threading
from dataclasses import dataclass

import numpy as np
import sounddevice as sd


@dataclass
class AudioParams:
    pitch_semitones: float = 0.0
    speed_ratio: float = 1.0
    tone_norm: float = 0.5
    volume_norm: float = 1.0
    reverb_norm: float = 0.0
    echo_norm: float = 0.0
    drive_norm: float = 0.0
    pan_norm: float = 0.5


class AudioEngine:
    def __init__(
        self,
        samplerate: int = 44100,
        blocksize: int = 1024,
        channels: int = 2,
        input_device: int | None = None,
        output_device: int | None = None,
    ) -> None:
        self.samplerate = samplerate
        self.blocksize = blocksize
        self.channels = channels
        self.input_device = input_device
        self.output_device = output_device
        self.params = AudioParams()
        self._lock = threading.Lock()
        self.stream: sd.Stream | None = None

        self._reverb_state = np.zeros((self.channels, int(self.samplerate * 0.18)), dtype=np.float32)
        self._reverb_index = 0
        self._echo_state = np.zeros((self.channels, int(self.samplerate * 0.45)), dtype=np.float32)
        self._echo_index = 0

    def start(self) -> None:
        if self.stream is not None:
            return

        try:
            self.stream = sd.Stream(
                samplerate=self.samplerate,
                blocksize=self.blocksize,
                device=(self.input_device, self.output_device),
                channels=self.channels,
                dtype="float32",
                callback=self._callback,
            )
        except Exception:
            print("Falling back to default audio devices...")
            self.stream = sd.Stream(
                samplerate=self.samplerate,
                blocksize=self.blocksize,
                device=(None, None),
                channels=self.channels,
                dtype="float32",
                callback=self._callback,
            )

        self.stream.start()

    def stop(self) -> None:
        if self.stream is None:
            return

        self.stream.stop()
        self.stream.close()
        self.stream = None

    def set_params(self, params: AudioParams) -> None:
        with self._lock:
            self.params = params

    def _callback(self, indata, outdata, frames, time_info, status) -> None:
        if status:
            print(status)

        audio = np.asarray(indata, dtype=np.float32).copy()

        with self._lock:
            params = AudioParams(**self.params.__dict__)

        audio = self._apply_pitch(audio, params.pitch_semitones)
        audio = self._apply_speed(audio, params.speed_ratio)
        audio = self._apply_tone(audio, params.tone_norm)
        audio = self._apply_reverb(audio, params.reverb_norm)
        audio = self._apply_echo(audio, params.echo_norm)
        audio = self._apply_drive(audio, params.drive_norm)
        audio = self._apply_pan(audio, params.pan_norm)
        outdata[:] = np.clip(audio * float(params.volume_norm), -1.0, 1.0)

    def _fit_block(self, audio: np.ndarray, frames: int) -> np.ndarray:
        if audio.shape[0] == frames:
            return audio.astype(np.float32, copy=False)
        if audio.shape[0] > frames:
            return audio[:frames].astype(np.float32, copy=False)

        pad = np.zeros((frames - audio.shape[0], audio.shape[1]), dtype=np.float32)
        return np.vstack((audio, pad))

    def _apply_pitch(self, audio: np.ndarray, semitones: float) -> np.ndarray:
        if abs(semitones) < 0.01:
            return audio

        factor = 2.0 ** (semitones / 12.0)
        frame_count = audio.shape[0]
        spectrum = np.fft.rfft(audio, axis=0)
        shifted = np.zeros_like(spectrum)
        for src_idx in range(spectrum.shape[0]):
            dst_idx = int(round(src_idx * factor))
            if dst_idx < shifted.shape[0]:
                shifted[dst_idx] += spectrum[src_idx]
        pitched = np.fft.irfft(shifted, n=frame_count, axis=0)
        return pitched.astype(np.float32)

    def _apply_speed(self, audio: np.ndarray, speed_ratio: float) -> np.ndarray:
        if abs(speed_ratio - 1.0) < 0.01:
            return audio

        factor = float(np.clip(speed_ratio, 0.65, 1.85))
        source_positions = np.arange(audio.shape[0], dtype=np.float32)
        target_positions = np.arange(0, audio.shape[0], factor, dtype=np.float32)
        stretched = np.zeros((target_positions.shape[0], audio.shape[1]), dtype=np.float32)

        for channel in range(audio.shape[1]):
            stretched[:, channel] = np.interp(
                target_positions,
                source_positions,
                audio[:, channel],
            )

        return self._fit_block(stretched, audio.shape[0])

    def _apply_tone(self, audio: np.ndarray, tone_norm: float) -> np.ndarray:
        tone = float(np.clip(tone_norm, 0.0, 1.0))
        smoothed = np.empty_like(audio)
        alpha = 0.15 + (0.8 * tone)

        smoothed[0] = audio[0]
        for idx in range(1, audio.shape[0]):
            smoothed[idx] = alpha * audio[idx] + ((1.0 - alpha) * smoothed[idx - 1])

        bright = audio - smoothed
        return ((1.0 - tone) * smoothed) + (tone * (audio + (0.45 * bright)))

    def _apply_reverb(self, audio: np.ndarray, reverb_norm: float) -> np.ndarray:
        mix = float(np.clip(reverb_norm, 0.0, 1.0))
        if mix <= 0.001:
            return audio

        output = audio.copy()
        decay = 0.25 + (mix * 0.6)
        for idx in range(audio.shape[0]):
            wet = self._reverb_state[:, self._reverb_index]
            current = audio[idx] + (wet * decay)
            self._reverb_state[:, self._reverb_index] = current
            output[idx] = ((1.0 - mix) * audio[idx]) + (mix * wet)
            self._reverb_index = (self._reverb_index + 1) % self._reverb_state.shape[1]

        return output

    def _apply_echo(self, audio: np.ndarray, echo_norm: float) -> np.ndarray:
        mix = float(np.clip(echo_norm, 0.0, 1.0))
        if mix <= 0.001:
            return audio

        output = audio.copy()
        decay = 0.2 + (mix * 0.55)
        for idx in range(audio.shape[0]):
            delayed = self._echo_state[:, self._echo_index]
            output[idx] = audio[idx] + (delayed * mix)
            self._echo_state[:, self._echo_index] = audio[idx] + (delayed * decay)
            self._echo_index = (self._echo_index + 1) % self._echo_state.shape[1]

        return output

    def _apply_drive(self, audio: np.ndarray, drive_norm: float) -> np.ndarray:
        drive = float(np.clip(drive_norm, 0.0, 1.0))
        if drive <= 0.001:
            return audio

        gain = 1.0 + (drive * 7.0)
        saturated = np.tanh(audio * gain)
        return ((1.0 - (0.5 * drive)) * audio) + ((0.5 + (0.5 * drive)) * saturated)

    def _apply_pan(self, audio: np.ndarray, pan_norm: float) -> np.ndarray:
        if audio.shape[1] < 2:
            return audio

        pan = float(np.clip(pan_norm, 0.0, 1.0))
        left_gain = np.cos(pan * np.pi * 0.5)
        right_gain = np.sin(pan * np.pi * 0.5)
        output = audio.copy()
        output[:, 0] *= left_gain
        output[:, 1] *= right_gain
        return output

    @staticmethod
    def list_devices() -> None:
        print(sd.query_devices())
