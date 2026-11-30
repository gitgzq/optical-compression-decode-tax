"""Reference (slow, straightforward) implementation of the fixed-width renderer.

Used only to check that render_fast.render_fixed_width_fast is pixel-identical
(render/check_parity.py). Same layout: justified Times New Roman on a fixed
width canvas, 3x supersampling, Lanczos downsampling, collapsed whitespace.
"""
from PIL import Image, ImageDraw

from render_fast import SUPERSAMPLE, load_font


def justify_line(draw, words, font, x, y, target_width):
    if len(words) == 1:
        draw.text((x, y), words[0], fill="black", font=font); return
    space_w = (target_width - sum(font.getlength(w) for w in words)) / (len(words) - 1); cx = x
    for w in words:
        draw.text((cx, y), w, fill="black", font=font); cx += font.getlength(w) + space_w


def render_fixed_width(text, font_size, width, out_path=None, supersample=SUPERSAMPLE, margin=28):
    big_fs = font_size * supersample; big_margin = margin * supersample; big_width = width * supersample
    font = load_font(big_fs); line_h = int(big_fs * 1.18); usable_w = big_width - 2 * big_margin
    lines, cur, cur_w = [], [], 0
    for w in text.split():
        ww = font.getlength(w + " ")
        if cur and cur_w + ww > usable_w:
            lines.append(cur); cur = [w]; cur_w = ww
        else:
            cur.append(w); cur_w += ww
    if cur:
        lines.append(cur)
    big_h = 2 * big_margin + line_h * len(lines)
    img = Image.new("RGB", (big_width, big_h), "white"); draw = ImageDraw.Draw(img); y = big_margin
    for i, lw in enumerate(lines):
        if i == len(lines) - 1 or len(lw) == 1:
            draw.text((big_margin, y), " ".join(lw), fill="black", font=font)
        else:
            justify_line(draw, lw, font, big_margin, y, usable_w)
        y += line_h
    img = img.resize((width, big_h // supersample), Image.LANCZOS)
    if out_path:
        img.save(out_path)
    return img, {"width": width, "height": big_h // supersample, "font_size": font_size, "lines": len(lines)}
