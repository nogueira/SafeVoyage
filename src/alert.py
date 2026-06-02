"""
DrowSAFE — Alert controller.

Drives alerts based on the current alert level.

Backend priority
----------------
1. GPIO buzzer (lgpio) — active piezo on GPIO 18, used on Raspberry Pi 5.
2. Pygame audio  — software beep generated via pygame.mixer, used when
   running on a laptop / dev machine without GPIO hardware.
3. Silent mode   — both unavailable; alert level is still tracked so
   the dashboard colour/banner continue to work.

The backend is selected once at startup.  The rest of the pipeline only
calls update(alert_level) and stop() — it never needs to know which
backend is active.
"""

import threading
import time
import logging
import numpy as np

log = logging.getLogger("drowsafe.alert")

# ---------------------------------------------------------------------------
# Backend 1: lgpio (Raspberry Pi 5 GPIO)
# ---------------------------------------------------------------------------
try:
    import lgpio
    _GPIO_CHIP = lgpio.gpiochip_open(0)
    _GPIO_AVAILABLE = True
    log.info("lgpio initialised successfully.")
except (ImportError, RuntimeError, Exception) as e:
    _GPIO_AVAILABLE = False
    _GPIO_CHIP = None
    log.warning("lgpio not available (%s) — will try pygame audio.", e)

# ---------------------------------------------------------------------------
# Backend 2: pygame audio (software beep fallback)
# ---------------------------------------------------------------------------
_PYGAME_AUDIO_AVAILABLE = False
if not _GPIO_AVAILABLE:
    try:
        import pygame
        if not pygame.get_init():
            pygame.init()
        pygame.mixer.init(frequency=44100, size=-16, channels=1, buffer=512)
        _PYGAME_AUDIO_AVAILABLE = True
        log.info("pygame.mixer initialised — software audio alerts enabled.")
    except Exception as e:
        log.warning("pygame.mixer not available (%s) — alerts will be silent.", e)

from config.config import BUZZER_PIN, BUZZER_WARNING_HZ, BUZZER_CRITICAL_HZ
from src.state_machine import ALERT, WARNING, CRITICAL

# ---------------------------------------------------------------------------
# Pygame beep generator
# ---------------------------------------------------------------------------
_BEEP_CACHE: dict = {}   # (freq_hz, duration_ms) -> pygame.mixer.Sound


def _make_beep(freq_hz: float = 880, duration_ms: int = 100,
               volume: float = 0.6) -> "pygame.mixer.Sound":
    """
    Generate a sine-wave beep Sound at the given frequency.
    Results are cached so the array is only computed once.
    """
    key = (freq_hz, duration_ms)
    if key in _BEEP_CACHE:
        return _BEEP_CACHE[key]

    sample_rate = 44100
    n_samples   = int(sample_rate * duration_ms / 1000)
    t           = np.linspace(0, duration_ms / 1000, n_samples, endpoint=False)
    wave        = (np.sin(2 * np.pi * freq_hz * t) * 32767 * volume).astype(np.int16)
    sound       = pygame.sndarray.make_sound(wave)
    _BEEP_CACHE[key] = sound
    return sound


# ---------------------------------------------------------------------------
# GPIO helpers
# ---------------------------------------------------------------------------
def _claim_pin(chip, pin):
    """Claim GPIO output pin, freeing it first if already busy."""
    try:
        lgpio.gpio_claim_output(chip, pin, 0)
        return True
    except Exception:
        pass
    try:
        lgpio.gpio_free(chip, pin)
        lgpio.gpio_claim_output(chip, pin, 0)
        log.info("GPIO pin %d reclaimed after busy state.", pin)
        return True
    except Exception as e:
        log.warning("Could not claim GPIO pin %d: %s — buzzer disabled.", pin, e)
        return False


# ---------------------------------------------------------------------------
# Alert controller
# ---------------------------------------------------------------------------
class AlertController:
    """
    Manages audible alerts for all three alert levels.

    A background thread runs continuously and drives whichever audio
    backend is available (GPIO buzzer or pygame software beep).
    """

    def __init__(self):
        self._level    = ALERT
        self._running  = True
        self._lock     = threading.Lock()
        self._pin_ok   = False

        if _GPIO_AVAILABLE and _GPIO_CHIP is not None:
            self._pin_ok = _claim_pin(_GPIO_CHIP, BUZZER_PIN)

        self._thread = threading.Thread(
            target=self._alert_loop, daemon=True, name="alert"
        )
        self._thread.start()

        backend = (
            "GPIO buzzer"   if self._pin_ok           else
            "pygame audio"  if _PYGAME_AUDIO_AVAILABLE else
            "silent (no audio backend)"
        )
        log.info("AlertController started — backend: %s", backend)

    def update(self, alert_level: int):
        """Set the current alert level (called once per frame)."""
        with self._lock:
            self._level = alert_level

    # -- GPIO helpers --------------------------------------------------------

    def _set_buzzer(self, state: bool):
        if self._pin_ok and _GPIO_CHIP is not None:
            try:
                lgpio.gpio_write(_GPIO_CHIP, BUZZER_PIN, 1 if state else 0)
            except Exception:
                pass

    # -- Pygame audio helpers ------------------------------------------------

    def _play_beep(self, freq_hz: float, duration_ms: int):
        """Play a non-blocking beep via pygame and wait for its duration."""
        if not _PYGAME_AUDIO_AVAILABLE:
            return
        try:
            sound = _make_beep(freq_hz, duration_ms)
            sound.play()
            time.sleep(duration_ms / 1000)
        except Exception:
            pass

    # -- Main alert loop -----------------------------------------------------

    def _alert_loop(self):
        while self._running:
            with self._lock:
                level = self._level

            if level == ALERT:
                # Silence — check level again quickly
                self._set_buzzer(False)
                time.sleep(0.1)

            elif level == WARNING:
                period = 1.0 / BUZZER_WARNING_HZ
                half   = period / 2

                if self._pin_ok:
                    # GPIO buzzer — square-wave bip
                    self._set_buzzer(True);  time.sleep(half)
                    self._set_buzzer(False); time.sleep(half)
                elif _PYGAME_AUDIO_AVAILABLE:
                    # Soft 600 Hz beep — less intrusive than critical
                    self._play_beep(600, int(half * 1000))
                    time.sleep(half)
                else:
                    time.sleep(period)

            elif level == CRITICAL:
                period = 1.0 / BUZZER_CRITICAL_HZ
                half   = period / 2

                if self._pin_ok:
                    # GPIO buzzer — fast square-wave
                    self._set_buzzer(True);  time.sleep(half)
                    self._set_buzzer(False); time.sleep(half)
                elif _PYGAME_AUDIO_AVAILABLE:
                    # Sharp 1000 Hz beep — clearly distinct from warning
                    self._play_beep(1000, int(half * 1000))
                    time.sleep(half)
                else:
                    time.sleep(period)

        # Cleanup on exit
        self._set_buzzer(False)

    # -- Shutdown ------------------------------------------------------------

    def stop(self):
        self._running = False
        self._thread.join(timeout=2.0)

        if self._pin_ok and _GPIO_CHIP is not None:
            try:
                lgpio.gpio_write(_GPIO_CHIP, BUZZER_PIN, 0)
                lgpio.gpio_free(_GPIO_CHIP, BUZZER_PIN)
                lgpio.gpiochip_close(_GPIO_CHIP)
            except Exception:
                pass

        if _PYGAME_AUDIO_AVAILABLE:
            try:
                pygame.mixer.stop()
            except Exception:
                pass

        log.info("AlertController stopped.")
