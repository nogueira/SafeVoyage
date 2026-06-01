"""
DrowSAFE — Fatigue scoring module.

Computes a composite fatigue score (0–100) from:
  - PERCLOS (primary signal)
  - Instantaneous EAR
  - Yawn frequency (MAR)
  - Head pose (pitch / nod)

The score drives the alert state machine.

Notes on PERCLOS
----------------
PERCLOS is, by definition, the *fraction of time* the eyes are closed over a
rolling window. It must therefore be measured against wall-clock time, not a
fixed frame count — on a Pi 5 the real pipeline FPS (MediaPipe @ 720p) is well
below the nominal 30 fps, so a frame-count window would silently represent a
much longer time span than intended.

Eye closure for PERCLOS uses a short debounce (EAR_RECOVERY_FRAMES) to reject
single-frame landmark noise, but it does NOT require the long
EAR_CONSEC_FRAMES "microsleep" gate — otherwise ordinary slow blinks never
count and PERCLOS is systematically under-reported.
"""

import time
import logging
from collections import deque
from config.config import (
    EAR_THRESHOLD,
    EAR_CONSEC_FRAMES,
    EAR_RECOVERY_FRAMES,
    MAR_THRESHOLD,
    HEAD_PITCH_THRESHOLD,
    HEAD_PITCH_OFFSET,
    PERCLOS_WINDOW_SEC,
    PERCLOS_THRESHOLD,
    FRAME_RATE,
    SCORE_WEIGHT_PERCLOS,
    SCORE_WEIGHT_EAR,
    SCORE_WEIGHT_MAR,
    SCORE_WEIGHT_HEAD_POSE,
)

log = logging.getLogger("drowsafe.scoring")


class FatigueScorer:
    """
    Maintains a rolling, time-based window of per-frame signals and produces a
    single fatigue score in the range [0, 100].

    Score interpretation
    --------------------
    0  – 39  : Alert
    40 – 69  : Warning
    70 – 100 : Critical
    """

    def __init__(self):
        # Safety cap on memory: ~2x the nominal frames in the window.
        max_frames = int(PERCLOS_WINDOW_SEC * FRAME_RATE * 2) or 1

        # PERCLOS rolling window: stores (timestamp, eye_closed) tuples,
        # pruned by wall-clock time so the window is always PERCLOS_WINDOW_SEC.
        self._eye_history: deque = deque(maxlen=max_frames)

        # Yawn / nod event timestamps over the same window.
        self._yawn_history: deque = deque(maxlen=max_frames)
        self._nod_history:  deque = deque(maxlen=max_frames)

        self._last_score: float   = 0.0
        self._yawn_in_progress    = False
        self._nod_in_progress     = False
        self._ear_low_count       = 0    # consecutive low-EAR frames
        self._ear_high_count      = 0    # consecutive high-EAR frames (grace period)
        self._microsleep          = False  # sustained-closure flag (EAR_CONSEC_FRAMES)

        log.info("FatigueScorer ready (PERCLOS window=%ds, time-based)", PERCLOS_WINDOW_SEC)

    def update(self, features) -> float:
        """
        Update rolling history with the latest frame's features and
        return the current fatigue score.

        If features is None (no face visible) the scorer holds its last score.
        """
        now = time.monotonic()

        if features is None:
            # No face detected — hold last score (don't reset, don't penalise).
            return self._last_score

        # --- Per-frame eye closure (debounced) ---
        if features.ear < EAR_THRESHOLD:
            self._ear_low_count  += 1
            self._ear_high_count  = 0
        else:
            self._ear_high_count += 1
            if self._ear_high_count >= EAR_RECOVERY_FRAMES:
                self._ear_low_count  = 0
                self._ear_high_count = 0

        # Debounced instantaneous closure feeds PERCLOS (counts slow blinks too).
        eye_closed = self._ear_low_count >= EAR_RECOVERY_FRAMES
        # Sustained closure = microsleep (kept as a separate, stronger signal).
        self._microsleep = self._ear_low_count >= EAR_CONSEC_FRAMES
        self._eye_history.append((now, eye_closed))

        # --- Yawning? (rising/falling-edge detection) ---
        yawning = features.mar > MAR_THRESHOLD
        if yawning and not self._yawn_in_progress:
            self._yawn_in_progress = True
        elif not yawning and self._yawn_in_progress:
            self._yawn_in_progress = False
            self._yawn_history.append(now)

        # --- Nodding? (offset-corrected pitch) ---
        nodding = (features.head_pitch - HEAD_PITCH_OFFSET) > HEAD_PITCH_THRESHOLD
        if nodding and not self._nod_in_progress:
            self._nod_in_progress = True
        elif not nodding and self._nod_in_progress:
            self._nod_in_progress = False
            self._nod_history.append(now)

        # --- Prune all histories by wall-clock time ---
        cutoff = now - PERCLOS_WINDOW_SEC
        while self._eye_history and self._eye_history[0][0] < cutoff:
            self._eye_history.popleft()
        while self._yawn_history and self._yawn_history[0] < cutoff:
            self._yawn_history.popleft()
        while self._nod_history and self._nod_history[0] < cutoff:
            self._nod_history.popleft()

        # --- PERCLOS ---
        perclos = self._compute_perclos()

        # --- Normalised sub-scores (each 0–1) ---
        ear_norm     = max(0.0, min(1.0, 1.0 - (features.ear / EAR_THRESHOLD)))
        perclos_norm = min(1.0, perclos / max(PERCLOS_THRESHOLD, 1e-6))

        yawns_per_min = len(self._yawn_history) / (PERCLOS_WINDOW_SEC / 60.0)
        mar_norm      = min(1.0, yawns_per_min / 6.0)

        nods_per_min  = len(self._nod_history) / (PERCLOS_WINDOW_SEC / 60.0)
        pose_norm     = min(1.0, nods_per_min / 10.0)

        # --- Composite weighted score ---
        raw = (
            SCORE_WEIGHT_PERCLOS   * perclos_norm +
            SCORE_WEIGHT_EAR       * ear_norm     +
            SCORE_WEIGHT_MAR       * mar_norm     +
            SCORE_WEIGHT_HEAD_POSE * pose_norm
        )

        score = round(min(100.0, max(0.0, raw * 100.0)), 1)
        self._last_score = score
        return score

    def _compute_perclos(self) -> float:
        """Fraction of frames in the window where eyes were closed, in [0, 1]."""
        if not self._eye_history:
            return 0.0
        closed = sum(1 for _, c in self._eye_history if c)
        return closed / len(self._eye_history)

    @property
    def perclos(self) -> float:
        """Current PERCLOS value (read-only)."""
        return self._compute_perclos()

    @property
    def microsleep(self) -> bool:
        """True while a sustained eye closure (>= EAR_CONSEC_FRAMES) is active."""
        return self._microsleep

    def reset(self):
        """Clear all rolling history (e.g. driver change)."""
        self._eye_history.clear()
        self._yawn_history.clear()
        self._nod_history.clear()
        self._last_score = 0.0
        self._ear_low_count  = 0
        self._ear_high_count = 0
        self._microsleep     = False
        log.info("FatigueScorer reset.")
