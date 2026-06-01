"""
DrowSAFE — Dashboard UI.

Pygame fullscreen dashboard for the Raspberry Pi Touch Display v1.1 (800×480).
Redesigned for a clean, product-grade look: brand title bar, circular fatigue
gauge, metric chips with mini-bars, and a colour-coded alert banner.

Layout (800×480)
----------------
  ┌───────────────────────────────────────────────┐
  │  ● DrowSAFE            [STATUS PILL]   12.3 fps │  title bar
  ├──────────────────────────────┬────────────────┤
  │                              │   ◜ SCORE ◝     │
  │        CAMERA FEED           │   (   72   )    │  circular gauge
  │      (rounded border)        │   EAR ▮▮▯ 0.11  │
  │                              │   MAR ▮▯▯ 0.32  │  metric chips
  │                              │   NOD ▮▯▯  +4°  │
  ├───────────────────────────────────────────────┤
  │  ⛔  WAKE UP — Pull over immediately!           │  alert banner
  └───────────────────────────────────────────────┘
"""

import math
import logging
import numpy as np

log = logging.getLogger("drowsafe.dashboard")

try:
    from config.config import (
        EAR_THRESHOLD, MAR_THRESHOLD, HEAD_PITCH_THRESHOLD, HEAD_PITCH_OFFSET,
    )
except ImportError:
    EAR_THRESHOLD = 0.13
    MAR_THRESHOLD = 0.45
    HEAD_PITCH_THRESHOLD = 20
    HEAD_PITCH_OFFSET = 0

try:
    import pygame
    _PYGAME_AVAILABLE = True
except ImportError:
    _PYGAME_AVAILABLE = False
    log.warning("Pygame not available — dashboard disabled.")

# ---- Palette ---------------------------------------------------------------
COLOURS = {
    0: (46, 204, 113),    # Green  — ALERT
    1: (243, 156, 18),    # Amber  — WARNING
    2: (231, 76, 60),     # Red    — CRITICAL
}
COLOURS_DIM = {
    0: (24, 78, 52),
    1: (92, 60, 12),
    2: (92, 30, 24),
}
STATUS_TEXT = {0: "MONITORING", 1: "WARNING", 2: "CRITICAL"}

BG_TOP        = (16, 18, 22)
BG_BASE       = (12, 13, 16)
PANEL         = (26, 28, 34)
PANEL_EDGE    = (44, 48, 58)
TEXT_PRIMARY  = (236, 240, 241)
TEXT_SECONDARY= (140, 150, 162)
TRACK         = (40, 44, 52)


class Dashboard:
    """Pygame fullscreen dashboard."""

    CAM_W_RATIO = 0.60
    TITLE_H     = 44
    BANNER_H    = 56

    def __init__(self, width: int = 800, height: int = 480, fullscreen: bool = True):
        self._width   = width
        self._height  = height
        self._running = _PYGAME_AVAILABLE
        self._screen  = None
        self._clock   = None

        if not _PYGAME_AVAILABLE:
            return

        pygame.init()
        flags = (pygame.FULLSCREEN | pygame.NOFRAME) if fullscreen else 0
        self._screen = pygame.display.set_mode((width, height), flags)
        pygame.display.set_caption("DrowSAFE")
        self._clock = pygame.time.Clock()

        self._font_brand = pygame.font.SysFont("dejavusans", 22, bold=True)
        self._font_score = pygame.font.SysFont("dejavusans", 64, bold=True)
        self._font_med   = pygame.font.SysFont("dejavusans", 24, bold=True)
        self._font_small = pygame.font.SysFont("dejavusans", 18)
        self._font_tiny  = pygame.font.SysFont("dejavusans", 14, bold=True)

        log.info("Dashboard initialised (%dx%d, fullscreen=%s)", width, height, fullscreen)

    # -- helpers --------------------------------------------------------------
    def _vgradient(self, top, bottom):
        """Fill the screen with a vertical gradient."""
        h = self._height
        for y in range(h):
            t = y / max(1, h - 1)
            col = (
                int(top[0] + (bottom[0] - top[0]) * t),
                int(top[1] + (bottom[1] - top[1]) * t),
                int(top[2] + (bottom[2] - top[2]) * t),
            )
            pygame.draw.line(self._screen, col, (0, y), (self._width, y))

    def _round_panel(self, rect, fill=PANEL, edge=PANEL_EDGE, radius=12, edge_w=1):
        pygame.draw.rect(self._screen, fill, rect, border_radius=radius)
        if edge_w:
            pygame.draw.rect(self._screen, edge, rect, width=edge_w, border_radius=radius)

    def _arc(self, cx, cy, r, start_deg, end_deg, colour, width):
        rect = pygame.Rect(cx - r, cy - r, 2 * r, 2 * r)
        pygame.draw.arc(self._screen, colour, rect,
                        math.radians(start_deg), math.radians(end_deg), width)

    # -- main render ----------------------------------------------------------
    def render(self, frame, score, alert_level, features,
               fps=None, simulated=False, microsleep=False):
        if not _PYGAME_AVAILABLE or self._screen is None:
            return

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                self._running = False
                return
            if event.type == pygame.KEYDOWN and event.key == pygame.K_ESCAPE:
                self._running = False
                return

        colour = COLOURS[alert_level]
        self._vgradient(BG_TOP, BG_BASE)

        self._draw_title_bar(alert_level, colour, fps, simulated)

        content_top = self.TITLE_H + 8
        content_bot = self._height - self.BANNER_H - 8
        cam_w = int(self._width * self.CAM_W_RATIO)

        cam_rect = pygame.Rect(10, content_top, cam_w - 16, content_bot - content_top)
        self._round_panel(cam_rect, fill=(20, 21, 25))
        if frame is not None:
            self._draw_camera(frame, cam_rect)

        metrics_rect = pygame.Rect(cam_w, content_top,
                                   self._width - cam_w - 10, content_bot - content_top)
        self._draw_metrics(metrics_rect, score, alert_level, features, colour, microsleep)

        self._draw_alert_banner(alert_level, colour)

        pygame.display.flip()
        self._clock.tick(60)

    def _draw_title_bar(self, alert_level, colour, fps, simulated):
        bar = pygame.Rect(0, 0, self._width, self.TITLE_H)
        pygame.draw.rect(self._screen, (10, 11, 14), bar)
        pygame.draw.line(self._screen, PANEL_EDGE, (0, self.TITLE_H), (self._width, self.TITLE_H))

        # Brand
        pygame.draw.circle(self._screen, colour, (22, self.TITLE_H // 2), 7)
        brand = self._font_brand.render("DrowSAFE", True, TEXT_PRIMARY)
        self._screen.blit(brand, (38, self.TITLE_H // 2 - brand.get_height() // 2))

        # Status pill (centre)
        label = STATUS_TEXT[alert_level]
        ls = self._font_tiny.render(label, True, (12, 13, 16) if alert_level == 0 else (255, 255, 255))
        pill_w = ls.get_width() + 28
        pill = pygame.Rect(self._width // 2 - pill_w // 2, 8, pill_w, self.TITLE_H - 16)
        pygame.draw.rect(self._screen, colour, pill, border_radius=14)
        self._screen.blit(ls, (pill.centerx - ls.get_width() // 2,
                               pill.centery - ls.get_height() // 2))

        # FPS / sim badge (right)
        rx = self._width - 10
        if simulated:
            sim = self._font_tiny.render("SIMULATION", True, (120, 130, 240))
            rx -= sim.get_width()
            self._screen.blit(sim, (rx, self.TITLE_H // 2 - sim.get_height() // 2))
            rx -= 12
        if fps is not None:
            f = self._font_small.render(f"{fps:.1f} fps", True, TEXT_SECONDARY)
            rx -= f.get_width()
            self._screen.blit(f, (rx, self.TITLE_H // 2 - f.get_height() // 2))

    def _draw_camera(self, frame, rect):
        import cv2
        if frame.ndim == 2:
            frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
        elif frame.shape[2] == 4:
            frame = frame[:, :, :3]

        h, w = frame.shape[:2]
        scale = min(rect.width / w, rect.height / h)
        nw, nh = int(w * scale), int(h * scale)
        frame = cv2.resize(frame, (nw, nh))
        surface = pygame.surfarray.make_surface(
            np.ascontiguousarray(np.transpose(frame, (1, 0, 2)))
        )
        ox = rect.x + (rect.width - nw) // 2
        oy = rect.y + (rect.height - nh) // 2
        self._screen.blit(surface, (ox, oy))

    def _draw_metrics(self, rect, score, alert_level, features, colour, microsleep):
        self._round_panel(rect)
        cx = rect.centerx
        gy = rect.y + 78
        r  = 58

        # Gauge track + value arc (270° sweep, starting at 135°)
        self._arc(cx, gy, r, 135, 135 + 270, TRACK, 12)
        sweep = 270 * max(0.0, min(1.0, score / 100.0))
        if sweep > 1:
            # pygame arc draws counter-clockwise; emulate by drawing small steps
            self._arc(cx, gy, r, 135, 135 + sweep, colour, 12)

        sval = self._font_score.render(f"{int(score)}", True, colour)
        self._screen.blit(sval, (cx - sval.get_width() // 2, gy - sval.get_height() // 2 - 4))
        cap = self._font_tiny.render("FATIGUE", True, TEXT_SECONDARY)
        self._screen.blit(cap, (cx - cap.get_width() // 2, gy + r - 6))

        # Metric chips
        y = gy + r + 28
        x = rect.x + 16
        chip_w = rect.width - 32

        def chip(label, value_str, frac, warn):
            nonlocal y
            c = COLOURS[2] if warn else colour
            self._screen.blit(self._font_tiny.render(label, True, TEXT_SECONDARY), (x, y))
            vs = self._font_med.render(value_str, True, TEXT_PRIMARY if not warn else c)
            self._screen.blit(vs, (x + chip_w - vs.get_width(), y - 4))
            # mini-bar
            by = y + 22
            pygame.draw.rect(self._screen, TRACK, (x, by, chip_w, 6), border_radius=3)
            fw = int(chip_w * max(0.0, min(1.0, frac)))
            if fw > 0:
                pygame.draw.rect(self._screen, c, (x, by, fw, 6), border_radius=3)
            y = by + 22

        if features:
            # EAR: closure fraction relative to threshold (1.0 = fully closed)
            ear_frac = max(0.0, min(1.0, 1.0 - features.ear / max(EAR_THRESHOLD, 1e-6)))
            chip("EYE CLOSURE (EAR)", f"{features.ear:.2f}", ear_frac,
                 warn=microsleep)
            mar_frac = max(0.0, min(1.0, features.mar / max(MAR_THRESHOLD, 1e-6)))
            chip("YAWN (MAR)", f"{features.mar:.2f}", mar_frac,
                 warn=features.mar > MAR_THRESHOLD)
            pitch = features.head_pitch - HEAD_PITCH_OFFSET
            pitch_frac = max(0.0, min(1.0, pitch / max(HEAD_PITCH_THRESHOLD, 1e-6)))
            chip("HEAD NOD (PITCH)", f"{pitch:+.0f}°", pitch_frac,
                 warn=pitch > HEAD_PITCH_THRESHOLD)
        else:
            chip("EYE CLOSURE (EAR)", "—", 0.0, False)
            chip("YAWN (MAR)", "—", 0.0, False)
            chip("HEAD NOD (PITCH)", "—", 0.0, False)

        if microsleep:
            ms = self._font_tiny.render("⚠ MICROSLEEP", True, COLOURS[2])
            self._screen.blit(ms, (rect.centerx - ms.get_width() // 2, rect.bottom - 24))

    def _draw_alert_banner(self, alert_level, colour):
        by = self._height - self.BANNER_H
        banner = pygame.Rect(0, by, self._width, self.BANNER_H)
        # horizontal gradient from dim to full colour
        dim = COLOURS_DIM[alert_level]
        for xpix in range(0, self._width, 4):
            t = xpix / self._width
            col = (int(dim[0] + (colour[0] - dim[0]) * t),
                   int(dim[1] + (colour[1] - dim[1]) * t),
                   int(dim[2] + (colour[2] - dim[2]) * t))
            pygame.draw.rect(self._screen, col, (xpix, by, 4, self.BANNER_H))

        if alert_level == 0:
            text = "Driver monitoring active — stay alert"
        elif alert_level == 1:
            text = "⚠  Drowsiness detected — please take a break"
        else:
            text = "⛔  WAKE UP — Pull over immediately!"
        s = self._font_med.render(text, True, (255, 255, 255))
        self._screen.blit(s, (self._width // 2 - s.get_width() // 2,
                              by + self.BANNER_H // 2 - s.get_height() // 2))

    def is_running(self) -> bool:
        return self._running

    def quit(self):
        if _PYGAME_AVAILABLE:
            pygame.quit()
        log.info("Dashboard closed.")
