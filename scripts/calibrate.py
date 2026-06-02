"""
DrowSAFE — Head-pitch calibration utility.

Measures the driver's natural resting head pitch so that
HEAD_PITCH_OFFSET in config/config.py can be set correctly.

Usage
-----
    python scripts/calibrate.py

    Optional flags:
      --duration  N   Sample for N seconds (default: 10)
      --write         Automatically write the result to config/config.py
      --simulate      Use SimulatedCamera (no hardware required)

What it does
------------
1. Opens the camera and runs MediaPipe FaceMesh for `duration` seconds.
2. Collects the raw head-pitch angle every frame.
3. Prints the mean and recommended HEAD_PITCH_OFFSET value.
4. If --write is passed, patches config/config.py in-place.

After calibration
-----------------
The printed value is the driver's resting pitch with the camera in its
mounted position.  Set HEAD_PITCH_OFFSET to that value so that a neutral
head position maps to 0° in the scoring/alert logic.
"""

import sys
import os
import time
import argparse
import logging

# Allow running from repo root or from scripts/
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
)
log = logging.getLogger("drowsafe.calibrate")


def _patch_config(offset: float) -> bool:
    """
    Replace the HEAD_PITCH_OFFSET line in config/config.py with the
    measured value.  Returns True on success.
    """
    config_path = os.path.join(
        os.path.dirname(__file__), "..", "config", "config.py"
    )
    config_path = os.path.normpath(config_path)

    try:
        with open(config_path, "r", encoding="utf-8") as f:
            lines = f.readlines()
    except FileNotFoundError:
        log.error("config/config.py not found at %s", config_path)
        return False

    new_lines = []
    patched = False
    for line in lines:
        if line.strip().startswith("HEAD_PITCH_OFFSET"):
            # Preserve inline comment if present
            comment_idx = line.find("#", line.index("=") + 1)
            if comment_idx != -1:
                comment = "  " + line[comment_idx:].rstrip()
            else:
                comment = "  # calibrated resting pitch (deg)\n"
            new_lines.append(f"HEAD_PITCH_OFFSET      = {offset:.1f}{comment}\n")
            patched = True
        else:
            new_lines.append(line)

    if not patched:
        log.error("HEAD_PITCH_OFFSET line not found in config.py — not writing.")
        return False

    with open(config_path, "w", encoding="utf-8") as f:
        f.writelines(new_lines)

    log.info("config/config.py updated: HEAD_PITCH_OFFSET = %.1f", offset)
    return True


def calibrate(duration: int = 10, write: bool = False, simulate: bool = False):
    from config.config import FRAME_WIDTH, FRAME_HEIGHT, FRAME_RATE, CAMERA_FLIP
    from src.camera   import Camera
    from src.detector import FaceDetector
    from src.features import FeatureExtractor

    log.info("=== DrowSAFE Head-Pitch Calibration ===")
    log.info("Sit in your normal driving position, look straight ahead.")
    log.info("Sampling for %d seconds — keep your head still.", duration)

    camera    = Camera(FRAME_WIDTH, FRAME_HEIGHT, FRAME_RATE,
                       simulate=simulate, flip=CAMERA_FLIP)
    detector  = FaceDetector(draw_landmarks=False)
    extractor = FeatureExtractor(FRAME_WIDTH, FRAME_HEIGHT)

    pitches   = []
    start     = time.perf_counter()
    deadline  = start + duration
    last_log  = start

    while time.perf_counter() < deadline:
        frame = camera.read()
        if frame is None:
            continue

        landmarks, _ = detector.process(frame)
        if landmarks is None:
            continue

        feat = extractor.extract(landmarks)
        pitches.append(feat.head_pitch)

        # Progress update every 2 seconds
        now = time.perf_counter()
        if now - last_log >= 2.0:
            remaining = int(deadline - now)
            log.info("  %ds remaining — %d samples collected", remaining, len(pitches))
            last_log = now

    camera.release()
    detector.close()

    if not pitches:
        log.error("No face detected during calibration. Check camera and lighting.")
        return

    # Drop the top/bottom 5% to remove blink artefacts
    pitches.sort()
    trim = max(1, int(len(pitches) * 0.05))
    trimmed = pitches[trim:-trim] if len(pitches) > 2 * trim else pitches
    offset = round(sum(trimmed) / len(trimmed), 1)

    log.info("─" * 50)
    log.info("Samples collected : %d  (trimmed: %d)", len(pitches), len(trimmed))
    log.info("Mean resting pitch: %.2f°", sum(trimmed) / len(trimmed))
    log.info("─" * 50)
    log.info("")
    log.info("  ► Recommended HEAD_PITCH_OFFSET = %.1f", offset)
    log.info("")
    log.info("Set this in config/config.py:")
    log.info("  HEAD_PITCH_OFFSET = %.1f", offset)

    if write:
        if _patch_config(offset):
            log.info("config/config.py updated automatically.")
        else:
            log.warning("Auto-write failed — update config/config.py manually.")
    else:
        log.info("Re-run with --write to apply this value automatically.")


def main():
    parser = argparse.ArgumentParser(
        description="DrowSAFE head-pitch calibration"
    )
    parser.add_argument("--duration", type=int, default=10,
                        help="Sampling duration in seconds (default: 10)")
    parser.add_argument("--write", action="store_true",
                        help="Write HEAD_PITCH_OFFSET to config/config.py")
    parser.add_argument("--simulate", action="store_true",
                        help="Use simulated camera (no hardware required)")
    args = parser.parse_args()

    calibrate(duration=args.duration, write=args.write, simulate=args.simulate)


if __name__ == "__main__":
    main()
