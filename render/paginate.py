"""Per-model working points and pagination (Sec. 2.1 and Appendix A, tab:render).

Each model gets the font size / canvas width chosen for it by accuracy on
QuALITY. A QuALITY article is one tall image (DeepSeek: pages); a LongBench-style
document is paginated so that no page is downscaled by the model's image
processor.
"""
import math

from PIL import Image

import render_fast as F

# model -> (font px, canvas width px). The second setting of tab:main is given as an alternative key.
WORKING_POINTS = {
    "qwen": (19, 1750), "qwen_14px": (14, 1500),
    "glm": (18, 1500), "glm_16px": (16, 1500),
    "kimi-k3": (14, 1500),
    "deepseek": (20, 1512), "deepseek_28px": (28, 1512),
}

K3_LINES_PER_PAGE = 400          # Kimi-K3: <= 512 patches of 14 px per side -> pages of 400 lines (about 6.5k px)
DS_CELL, DS_HMAX, DS_MINPX = 42, 1134, 295936   # DeepSeek: 14 px patches, 3x3 merge -> 42 px per token; <= 1,024 tokens per image


def ds_tokens(w, h):
    """DeepSeek-V4.1 image tokens of an undownscaled w x h image (plan_image_grid of its processor)."""
    p = 14; bw, bh = math.ceil(w / p) * p, math.ceil(h / p) * p
    nh, nw = math.ceil((bh // p) / 3), math.ceil((bw // p) / 3)
    return nh * (nw + 1) + 2


def _lines(text, fs, width):
    S = F.SUPERSAMPLE; font = F._get_font(fs * S)
    return F.layout(text, font, width * S - 2 * 28 * S)


def render_single(text, fs, width):
    """One tall image (QuALITY for Qwen, GLM, Kimi-K3)."""
    img, info = F.render_fixed_width_fast(text, fs, width)
    return [img], [info]


def render_pages_k3(text, fs=14, width=1500, lpp=K3_LINES_PER_PAGE):
    lines = _lines(text, fs, width); pages, infos = [], []
    for s in range(0, max(len(lines), 1), lpp):
        txt = " ".join(" ".join(l) for l in lines[s:s + lpp])
        img, info = F.render_fixed_width_fast(txt, fs, width)
        assert info["lines"] == len(lines[s:s + lpp])   # re-layout of a chunk equals the layout of the whole document
        pages.append(img); infos.append(info)
    return pages, infos


def render_pages_ds(text, fs=20, width=1512):
    """DeepSeek LongBench-style pagination: pages of at most 1,134 px cut between text lines, padded to a multiple of 42 px."""
    S = F.SUPERSAMPLE; lpp = (DS_HMAX * S - 2 * 28 * S) // int(fs * S * 1.18)
    lines = _lines(text, fs, width); pages, infos = [], []
    for s in range(0, max(len(lines), 1), lpp):
        txt = " ".join(" ".join(l) for l in lines[s:s + lpp])
        img, info = F.render_fixed_width_fast(txt, fs, width)
        h0 = info["height"]; assert h0 <= DS_HMAX
        h = max(math.ceil(h0 / DS_CELL) * DS_CELL, math.ceil(DS_MINPX / width / DS_CELL) * DS_CELL)
        if h != h0:
            pg = Image.new(img.mode, (width, h), 255); pg.paste(img, (0, 0)); img = pg
        t = ds_tokens(width, h); assert t <= 1024
        pages.append(img); infos.append(dict(info, height=h, img_tokens=t))
    return pages, infos


def split_tall_ds(img, width=1512):
    """DeepSeek QuALITY: cut one tall image into pages of <= 1,134 px at all-white pixel rows (never through text)."""
    import numpy as np
    g = np.asarray(img.convert("L")); blank = g.min(axis=1) >= 250; H = g.shape[0]; y = 0; cuts = []
    while y < H:
        if H - y <= DS_HMAX:
            cut = H
        else:
            cut = y + DS_HMAX
            while cut > y + DS_HMAX // 2 and not blank[cut - 1]:
                cut -= 1
            assert blank[cut - 1]
        cuts.append((y, cut)); y = cut
    pages, infos = [], []
    for a0, a1 in cuts:
        h = max(math.ceil((a1 - a0) / DS_CELL) * DS_CELL, math.ceil(DS_MINPX / width / DS_CELL) * DS_CELL)
        pg = Image.new("L", (width, h), 255); pg.paste(img.convert("L").crop((0, a0, width, a1)), (0, 0))
        t = ds_tokens(width, h); assert t <= 1024
        pages.append(pg); infos.append(dict(width=width, height=h, img_tokens=t))
    return pages, infos


def render_document(text, model, benchmark):
    """benchmark: 'quality' (one article) or 'longbench' (LongBench, full-size sets, RULER)."""
    fs, width = WORKING_POINTS[model]
    if model.startswith("deepseek"):
        if benchmark == "quality":
            img, _ = F.render_fixed_width_fast(text, fs, width)
            return split_tall_ds(img, width)
        return render_pages_ds(text, fs, width)
    if benchmark == "longbench":
        if not model.startswith("kimi-k3"):
            raise ValueError("LongBench was run with Kimi-K3 and DeepSeek only")
        return render_pages_k3(text, fs, width)
    return render_single(text, fs, width)
