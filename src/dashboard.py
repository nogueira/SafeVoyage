"""
DrowSAFE — Dashboard UI  (v2 · Modern Redesign)

Design principles for driver safety
-------------------------------------
- GLANCEABILITY: the fatigue score and alert colour are readable in < 1 second.
- HIERARCHY: score (hero) → alert banner → metric chips.
  The driver never needs to read anything; colour alone carries the state.
- MINIMAL NOISE: no decorative elements, no movement, no animation that draws
  the eye away from the road.
- DARK THEME: reduces glare at night; alert colours pop without blinding.
- COLOUR PROPAGATION: the same alert colour (green / amber / red) is applied
  to the camera border glow, the gauge arc, the metric bars, and the banner.
  Changing level = whole UI flips colour simultaneously.

Layout  800 × 480
------------------
  ┌────────────────────────────────────────────────────────┐
  │ ● DrowSAFE              [MONITORING]           30 fps  │  36 px title
  ├──────────────────────────────┬─────────────────────────┤
  │                              │    ◜ 72 ◝  FATIGUE      │
  │     CAMERA FEED              │                         │
  │   (rounded + colour glow)    │  EYE  [████████░░] 0.18 │
  │                              │  YWN  [███░░░░░░░] 0.22 │
  │                              │  NOD  [██░░░░░░░░]  +3° │
  ├──────────────────────────────┴─────────────────────────┤
  │   ⚠  Drowsiness detected — please take a break         │  50 px banner
  └────────────────────────────────────────────────────────┘
"""

import math
import logging
import numpy as np

log = logging.getLogger("drowsafe.dashboard")

try:
    from config.config import (
        EAR_THRESHOLD, MAR_THRESHOLD,
        HEAD_PITCH_THRESHOLD, HEAD_PITCH_OFFSET,
    )
except ImportError:
    EAR_THRESHOLD       = 0.13
    MAR_THRESHOLD       = 0.45
    HEAD_PITCH_THRESHOLD = 20
    HEAD_PITCH_OFFSET   = 0

try:
    import pygame
    _PYGAME_AVAILABLE = True
except ImportError:
    _PYGAME_AVAILABLE = False
    log.warning("Pygame not available — dashboard disabled.")


# ─── Colour Palette ──────────────────────────────────────────────────────────
#  Alert accent colours — propagated to ALL visual elements.
ALERT_COL = {
    0: (  0, 210, 120),   # emerald green
    1: (255, 175,   0),   # warm amber
    2: (255,  55,  70),   # vivid red
}
ALERT_DIM = {            # muted version for gradient backgrounds
    0: (  0,  36,  20),
    1: ( 48,  34,   0),
    2: ( 52,  11,  15),
}
STATUS_LABEL = {0: "MONITORING", 1: "WARNING", 2: "CRITICAL"}

# Surface / typography palette
BG          = (  8,  10,  14)   # near-black canvas
PANEL       = ( 16,  18,  25)   # card background
BORDER      = ( 36,  41,  56)   # subtle card edge
TEXT_HI     = (236, 240, 245)   # primary text
TEXT_MID    = (138, 153, 170)   # secondary text
TEXT_DIM    = ( 70,  84,  98)   # dimmed labels
TRACK       = ( 26,  30,  42)   # arc / bar background


class Dashboard:
    """Pygame fullscreen dashboard — v2 Modern Redesign."""

    CAM_W_RATIO = 0.58   # fraction of width used by camera panel
    TITLE_H     = 36     # px
    BANNER_H    = 50     # px
    ARC_RADIUS  = 52     # fatigue gauge arc radius
    ARC_THICK   = 11     # fatigue gauge arc thickness

    def __init__(self, width: int = 800, height: int = 480,
                 fullscreen: bool = True):
        self._w       = width
        self._h       = height
        self._running = _PYGAME_AVAILABLE

        if not _PYGAME_AVAILABLE:
            return

        pygame.init()
        flags = (pygame.FULLSCREEN | pygame.NOFRAME) if fullscreen else 0
        self._screen = pygame.display.set_mode((width, height), flags)
        pygame.display.set_caption("DrowSAFE")
        self._clock  = pygame.time.Clock()

        # Typography — sizes tuned for 800×480 glanceability
        self._f_brand  = pygame.font.SysFont("dejavusans", 20, bold=True)
        self._f_score  = pygame.font.SysFont("dejavusans", 66, bold=True)
        self._f_value  = pygame.font.SysFont("dejavusans", 20, bold=True)
        self._f_label  = pygame.font.SysFont("dejavusans", 13, bold=True)
        self._f_banner = pygame.font.SysFont("dejavusans", 21, bold=True)
        self._f_pill   = pygame.font.SysFont("dejavusans", 13, bold=True)
        self._f_meta   = pygame.font.SysFont("dejavusans", 15)

        log.info("Dashboard v2 ready (%dx%d, fullscreen=%s)",
                 width, height, fullscreen)

    # ─── Low-level drawing ────────────────────────────────────────────────

    def _panel(self, rect, fill=PANEL, border=BORDER, radius=13, bw=1):
        pygame.draw.rect(self._screen, fill, rect, border_radius=radius)
        if bw:
            pygame.draw.rect(self._screen, border, rect,
                             width=bw, border_radius=radius)

    def _glow_border(self, rect, colour, radius=13, layers=4, max_alpha=55):
        """
        Soft luminous glow around a rounded rectangle.
        Uses per-pixel alpha so the BG darkens toward the edges naturally.
        """
        for i in range(layers, 0, -1):
            exp  = i * 3
            r    = rect.inflate(exp * 2, exp * 2)
            surf = pygame.Surface(r.size, pygame.SRCALPHA)
            a    = int(max_alpha * i / layers)
            pygame.draw.rect(
                surf, (*colour, a),
                surf.get_rect(), border_radius=radius + exp, width=exp + 1,
            )
            self._screen.blit(surf, r.topleft)

    def _arc(self, cx, cy, r, start_deg, end_deg, colour, width):
        """Draw an arc; angles in degrees CCW from 3-o'clock (pygame convention)."""
        if abs(end_deg - start_deg) < 0.5:
            return
        rect = pygame.Rect(cx - r, cy - r, 2 * r, 2 * r)
        pygame.draw.arc(self._screen, colour, rect,
                        math.radians(start_deg), math.radians(end_deg), width)

    def _hgradient(self, rect, left_col, right_col):
        """Fill rect with a horizontal colour gradient (2 px columns)."""
        w = rect.width
        for x in range(0, w, 2):
            t = x / max(w - 1, 1)
            col = (
                int(left_col[0] + (right_col[0] - left_col[0]) * t),
                int(left_col[1] + (right_col[1] - left_col[1]) * t),
                int(left_col[2] + (right_col[2] - left_col[2]) * t),
            )
            pygame.draw.rect(self._screen, col,
                             (rect.x + x, rect.y, 2, rect.height))

    def _text(self, font, text, colour, pos, anchor="topleft"):
        """Blit text with optional centring anchor."""
        surf = font.render(text, True, colour)
        r    = surf.get_rect(**{anchor: pos})
        self._screen.blit(surf, r)

    # ─── Title bar ────────────────────────────────────────────────────────

    def _draw_title(self, level, colour, fps, simulated):
        pygame.draw.rect(self._screen, (10, 12, 17),
                         pygame.Rect(0, 0, self._w, self.TITLE_H))
        pygame.draw.line(self._screen, BORDER,
                         (0, self.TITLE_H - 1), (self._w, self.TITLE_H - 1))

        # Brand dot + wordmark
        cy = self.TITLE_H // 2
        pygame.draw.circle(self._screen, colour, (18, cy), 6)
        self._text(self._f_brand, "DrowSAFE", TEXT_HI, (32, cy), "midleft")

        # Status pill (centred)
        label = STATUS_LABEL[level]
        txt   = self._f_pill.render(label, True,
                                     (10, 12, 17) if level == 0 else TEXT_HI)
        pw, ph = txt.get_width() + 24, 22
        pill   = pygame.Rect(self._w // 2 - pw // 2, cy - ph // 2, pw, ph)
        pygame.draw.rect(self._screen, colour, pill, border_radius=11)
        self._screen.blit(txt, (pill.centerx - txt.get_width() // 2,
                                pill.centery - txt.get_height() // 2))

        # Right side: fps / simulation badge
        rx = self._w - 10
        if simulated:
            s   = self._f_meta.render("SIMULATION", True, (120, 130, 240))
            rx -= s.get_width()
            self._screen.blit(s, (rx, cy - s.get_height() // 2))
            rx -= 12
        if fps is not None:
            f   = self._f_meta.render(f"{fps:.0f} fps", True, TEXT_DIM)
            rx -= f.get_width()
            self._screen.blit(f, (rx, cy - f.get_height() // 2))

    # ─── Camera panel ────────────────────────────────────────────────────

    def _draw_camera(self, frame, rect, level, colour):
        import cv2

        # Dark background behind the video
        pygame.draw.rect(self._screen, (10, 11, 16), rect, border_radius=14)

        if frame is not None:
            if frame.ndim == 2:
                frame = cv2.cvtColor(frame, cv2.COLOR_GRAY2RGB)
            elif frame.shape[2] == 4:
                frame = frame[:, :, :3]
            h, w    = frame.shape[:2]
            scale   = min(rect.width / w, rect.height / h)
            nw, nh  = int(w * scale), int(h * scale)
            resized = cv2.resize(frame, (nw, nh))
            surface = pygame.surfarray.make_surface(
                np.ascontiguousarray(np.transpose(resized, (1, 0, 2)))
            )
            ox = rect.x + (rect.width  - nw) // 2
            oy = rect.y + (rect.height - nh) // 2
            self._screen.blit(surface, (ox, oy))

        # Glow intensity scales with alert level (monitoring is subtle)
        glow_alpha = {0: 28, 1: 55, 2: 85}[level]
        self._glow_border(rect, colour, radius=14,
                          layers=4, max_alpha=glow_alpha)
        # Solid border drawn on top of glow
        border_col = colour if level > 0 else BORDER
        pygame.draw.rect(self._screen, border_col, rect,
                         width=2, border_radius=14)

    # ─── Metrics panel ───────────────────────────────────────────────────

    def _draw_metrics(self, rect, score, level, features, colour, microsleep):
        self._panel(rect, radius=14)

        cx  = rect.centerx
        gy  = rect.y + 80
        R   = self.ARC_RADIUS
        THK = self.ARC_THICK

        # Gauge: 270° arc starting at 7-o'clock (135°), filling clockwise.
        # Track (full ring) then value ring on top.
        self._arc(cx, gy, R, 135, 135 + 270, TRACK, THK)

        sweep = 270 * max(0.0, min(1.0, score / 100.0))
        if sweep > 1:
            self._arc(cx, gy, R, 135, 135 + sweep, colour, THK)

        # Score number
        self._text(self._f_score, str(int(score)), colour,
                   (cx, gy), "center")
        # "FATIGUE" label below gauge
        self._text(self._f_label, "FATIGUE", TEXT_DIM,
                   (cx, gy + R + 1), "midtop")

        # ── Metric rows ──────────────────────────────────────────────────
        ROW_H = 38         # px per metric row
        pad   = 12
        bw    = rect.width - pad * 2
        y     = gy + R + 20

        def row(label: str, val_str: str, frac: float, warn: bool):
            nonlocal y
            c = ALERT_COL[2] if warn else colour

            # Label
            self._text(self._f_label, label, TEXT_DIM, (rect.x + pad, y))
            # Value right-aligned, highlighted when in warning
            self._text(self._f_value, val_str,
                       c if warn else TEXT_HI,
                       (rect.right - pad, y - 2), "topright")
            # Mini progress bar
            by = y + 17
            pygame.draw.rect(self._screen, TRACK,
                             (rect.x + pad, by, bw, 5), border_radius=3)
            fw = int(bw * max(0.0, min(1.0, frac)))
            if fw > 2:
                pygame.draw.rect(self._screen, c,
                                 (rect.x + pad, by, fw, 5), border_radius=3)
            y += ROW_H

        if features:
            ear_frac   = max(0.0, min(1.0,
                            1.0 - features.ear / max(EAR_THRESHOLD, 1e-6)))
            mar_frac   = max(0.0, min(1.0,
                            features.mar / max(MAR_THRESHOLD, 1e-6)))
            pitch      = features.head_pitch - HEAD_PITCH_OFFSET
            pitch_frac = max(0.0, min(1.0,
                            pitch / max(HEAD_PITCH_THRESHOLD, 1e-6)))
            row("EYE", f"{features.ear:.2f}", ear_frac,
                microsleep)
            row("YWN", f"{features.mar:.2f}", mar_frac,
                features.mar > MAR_THRESHOLD)
            row("NOD", f"{pitch:+.0f}°",      pitch_frac,
                pitch > HEAD_PITCH_THRESHOLD)
        else:
            row("EYE", "—", 0.0, False)
            row("YWN", "—", 0.0, False)
            row("NOD", "—", 0.0, False)

        # Microsleep badge
        if microsleep:
            badge = self._f_label.render("⚠ MICROSLEEP", True, ALERT_COL[2])
            bx    = rect.centerx - badge.get_width() // 2
            by_b  = rect.bottom - 20
            pill  = pygame.Rect(bx - 8, by_b - 3,
                                badge.get_width() + 16,
                                badge.get_height() + 6)
            pygame.draw.rect(self._screen, ALERT_DIM[2], pill, border_radius=8)
            self._screen.blit(badge, (bx, by_b))

    # ─── Alert banner ────────────────────────────────────────────────────

    def _draw_banner(self, level, colour):
        by     = self._h - self.BANNER_H
        banner = pygame.Rect(0, by, self._w, self.BANNER_H)

        if level == 0:
            # Level 0 — barely visible. Driver must not be distracted.
            pygame.draw.rect(self._screen, (11, 13, 17), banner)
            pygame.draw.line(self._screen, BORDER, (0, by), (self._w, by))
            self._text(self._f_meta,
                       "Driver monitoring active",
                       TEXT_DIM,
                       (self._w // 2, by + self.BANNER_H // 2), "center")
        else:
            # Levels 1 & 2 — full-width colour gradient, immediately visible.
            dim = ALERT_DIM[level]
            self._hgradient(banner, dim, colour)
            # Crisp top edge line
            pygame.draw.line(self._screen, colour, (0, by), (self._w, by), 2)

            msg = (
                "⚠   Drowsiness detected — please take a break"
                if level == 1 else
                "⛔   WAKE UP — Pull over immediately!"
            )
            self._text(self._f_banner, msg, TEXT_HI,
                       (self._w // 2, by + self.BANNER_H // 2), "center")

    # ─── Main render loop ────────────────────────────────────────────────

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

        colour = ALERT_COL[alert_level]

        # Canvas
        self._screen.fill(BG)

        # Title bar
        self._draw_title(alert_level, colour, fps, simulated)

        # Content bounds
        top   = self.TITLE_H + 8
        bot   = self._h - self.BANNER_H - 8
        cam_w = int(self._w * self.CAM_W_RATIO)

        cam_rect = pygame.Rect(8,          top, cam_w - 12,            bot - top)
        met_rect = pygame.Rect(cam_w + 4,  top, self._w - cam_w - 12,  bot - top)

        self._draw_camera(frame, cam_rect, alert_level, colour)
        self._draw_metrics(met_rect, score, alert_level,
                           features, colour, microsleep)
        self._draw_banner(alert_level, colour)

        pygame.display.flip()
        self._clock.tick(60)

    def is_running(self) -> bool:
        return self._running

    def quit(self):
        if _PYGAME_AVAILABLE:
            pygame.quit()
        log.info("Dashboard closed.")
