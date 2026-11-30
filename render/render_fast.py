"""Text-to-image renderer used for all image inputs of the paper.

Layout (Appendix A): Times New Roman, black on white, 28 px margin, line height
int(3 * fs * 1.18) / 3 (about 1.18 x font size), justified lines (last line left
aligned), all whitespace collapsed to single spaces, drawn at 3x resolution and
downsampled with a Lanczos filter. The canvas has a fixed width and grows in
height with the content.

`render_fixed_width_fast` is pixel-identical to the straightforward reference
implementation `render_reference.render_fixed_width` (checked by
`render/check_parity.py`), but caches word bitmaps and can render horizontal
strips in parallel (lines never overlap: line height exceeds ascent + descent).

Pixel-exact reproduction requires the same font file and Pillow's BASIC layout
engine: Pillow wheels built with Raqm/HarfBuzz apply kerning, which changes line
breaks. See README ("Font") for the expected font file and its sha256.
"""
import math, os
from concurrent.futures import ProcessPoolExecutor

from PIL import Image, ImageDraw, ImageFont

SUPERSAMPLE = 3
FONT_SHA256 = "f3b4ffff71c2a0c7227d37497683b2498fb2d0a4e8beae26f022e3ccfcaabfa3"   # Times New Roman.ttf used in the paper


def font_path():
    p = os.environ.get("T2I_FONT", "")
    if p and os.path.exists(p):
        return p
    for c in ("/System/Library/Fonts/Supplemental/Times New Roman.ttf", "/usr/share/fonts/truetype/msttcorefonts/Times_New_Roman.ttf",
              os.path.join(os.path.dirname(__file__), "fonts", "Times New Roman.ttf")):
        if os.path.exists(c):
            return c
    raise FileNotFoundError("Times New Roman.ttf not found: set T2I_FONT=/path/to/font.ttf (see README, section Font)")


def load_font(size):
    return ImageFont.truetype(font_path(), size, layout_engine=ImageFont.Layout.BASIC)


_font = None; _fs = None; _cache = {}; _len = {}


def _get_font(big_fs):
    global _font, _fs, _cache, _len
    if _fs != big_fs:
        _font = load_font(big_fs); _fs = big_fs; _cache = {}; _len = {}
    return _font


def _glen(font, s):
    v = _len.get(s)
    if v is None:
        v = _len[s] = font.getlength(s)
    return v


def _word(draw, font, x, y, w, use_cache):
    # same as ImageDraw.text: integer origin plus the fractional start passed to getmask2
    xi = int(x); start = (math.modf(x)[0], 0.0); key = (w, start[0])
    if use_cache and key in _cache:
        mask, off = _cache[key]
    else:
        mask, off = font.getmask2(w, "L", None, None, None, 0, None, 0, start, stroke_filled=True)
        if use_cache:
            _cache[key] = (mask, off)
    draw.draw.draw_bitmap((xi + off[0], y + off[1]), mask, 0)


def layout(text, font, usable_w):
    """Greedy line breaking on whitespace-collapsed words."""
    lines, cur, cw = [], [], 0
    for w in text.split():
        ww = _glen(font, w + " ")
        if cur and cw + ww > usable_w:
            lines.append(cur); cur = [w]; cw = ww
        else:
            cur.append(w); cw += ww
    if cur:
        lines.append(cur)
    return lines


def _draw_lines(lines, last_idx, first_idx, font, big_margin, usable_w, line_h, big_width, strip_h, y0, use_cache):
    img = Image.new("L", (big_width, strip_h), 255); d = ImageDraw.Draw(img); y = y0
    for k, lw in enumerate(lines):
        i = first_idx + k
        if i == last_idx or len(lw) == 1:
            _word(d, font, big_margin, y, " ".join(lw), use_cache)
        else:
            tw = sum(_glen(font, w) for w in lw); sp = (usable_w - tw) / (len(lw) - 1); cx = big_margin
            for w in lw:
                _word(d, font, cx, y, w, use_cache); cx += _glen(font, w) + sp
        y += line_h
    return img


def _strip_job(args):
    (lines, last_idx, first_idx, big_fs, big_margin, usable_w, line_h, big_width, strip_h, y0, width, use_cache) = args
    font = _get_font(big_fs)
    img = _draw_lines(lines, last_idx, first_idx, font, big_margin, usable_w, line_h, big_width, strip_h, y0, use_cache)
    return img.resize((width, strip_h), Image.LANCZOS).tobytes()   # horizontal pass only


_pool = None


def get_pool(n):
    global _pool
    if _pool is None or _pool._max_workers != n:
        _pool = ProcessPoolExecutor(n)
    return _pool


def render_fixed_width_fast(text, font_size, width, out_path=None, supersample=SUPERSAMPLE, margin=28, workers=0, use_cache=True, png_level=6, gray=True):
    """Render `text` on a canvas of fixed `width` (px). Returns (PIL image, info dict); saves a PNG if out_path is given."""
    big_fs = font_size * supersample; big_margin = margin * supersample; big_width = width * supersample
    font = _get_font(big_fs); line_h = int(big_fs * 1.18); usable_w = big_width - 2 * big_margin
    lines = layout(text, font, usable_w); big_h = 2 * big_margin + line_h * len(lines); last = len(lines) - 1
    if workers <= 1:
        img = _draw_lines(lines, last, 0, font, big_margin, usable_w, line_h, big_width, big_h, big_margin, use_cache)
        img = img.resize((width, big_h // supersample), Image.LANCZOS)
    else:
        n = min(workers, len(lines)); per = math.ceil(len(lines) / n); jobs = []
        for s in range(0, len(lines), per):
            e = min(s + per, len(lines))
            top = 0 if s == 0 else big_margin + s * line_h
            bot = big_h if e == len(lines) else big_margin + e * line_h
            jobs.append((lines[s:e], last, s, big_fs, big_margin, usable_w, line_h, big_width, bot - top, big_margin + s * line_h - top, width, use_cache))
        parts = list(get_pool(workers).map(_strip_job, jobs))
        img = Image.frombytes("L", (width, big_h), b"".join(parts)).resize((width, big_h // supersample), Image.LANCZOS)   # vertical pass
    if not gray:
        img = img.convert("RGB")
    if out_path:
        img.save(out_path, compress_level=png_level)
    return img, {"width": width, "height": big_h // supersample, "font_size": font_size, "lines": len(lines)}
