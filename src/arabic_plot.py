"""
Helper for rendering Arabic text correctly in matplotlib.

matplotlib does not shape (connect) or bidi-order Arabic letters by default, so
raw Arabic labels appear as disconnected, left-to-right glyphs. This module:

  * registers an Arabic-capable TTF font (Arial / Tahoma on Windows)
  * reshapes + applies the bidi algorithm so labels render as proper RTL Arabic

If the shaping libraries or font are unavailable, ar() falls back to a simple
reversed string and the caller still gets a readable (if imperfect) label.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib
from matplotlib import font_manager

_FONT_CANDIDATES = [
    Path("C:/Windows/Fonts/arial.ttf"),
    Path("C:/Windows/Fonts/tahoma.ttf"),
]

_shaper = None
_bidi = None
_font_ready = False


def _init() -> None:
    global _shaper, _bidi, _font_ready
    if _font_ready:
        return
    # register a font that actually contains Arabic glyphs
    for fp in _FONT_CANDIDATES:
        if fp.exists():
            font_manager.fontManager.addfont(str(fp))
            name = font_manager.FontProperties(fname=str(fp)).get_name()
            matplotlib.rcParams["font.family"] = name
            break
    try:
        import arabic_reshaper
        from bidi.algorithm import get_display
        _shaper = arabic_reshaper.reshape
        _bidi = get_display
    except Exception:
        _shaper = None
        _bidi = None
    _font_ready = True


def ar(text: str) -> str:
    """Return a display-ready version of an Arabic string for matplotlib."""
    _init()
    if _shaper and _bidi:
        return _bidi(_shaper(str(text)))
    # fallback: reverse so at least order looks right
    return str(text)[::-1]
