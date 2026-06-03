# Voice Modulation System

This project turns one hand into a live controller for song and voice effects.

It reads audio from a selected input device, applies effects in real time, and updates those effects using webcam hand gestures. To control music from Spotify, YouTube, or similar apps, route their sound into the selected input device by using:

- Windows `Stereo Mix`, if your sound card provides it
- A virtual cable such as `VB-Cable`
- A loopback-capable device exposed by your audio driver

## Gesture Mapping

- `Hand height`: pitch
- `Palm openness`: speed
- `Thumb-index pinch`: volume
- `Index horizontal position`: tone / brightness
- `Middle finger extension`: reverb
- `Ring finger extension`: echo
- `Pinky extension`: drive / distortion
- `Wrist horizontal position`: pan

## Run

Create or activate your virtual environment, then install dependencies:

```powershell
pip install -r requirements.txt
```

List audio devices:

```powershell
python main.py --list-devices
```

Run the system:

```powershell
python main.py --input-device 3 --output-device 5
```

Replace the device ids with the ones printed on your machine.

If you omit `--input-device`, the app will try to auto-pick `Stereo Mix` first. On your current machine that device is available, so that is the best starting point for Spotify/YouTube audio capture.

## Notes

- The program processes whatever comes from the chosen audio input, so it can work with browser audio, Spotify, VLC, microphone audio, or mixed desktop audio.
- For the cleanest result, choose a stereo input source.
- The pitch and speed effects are lightweight real-time approximations intended for a project/demo workflow.
