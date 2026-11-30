#!/usr/bin/env python3
"""Check that the fast renderer is pixel-identical to the reference renderer and report the font file in use.

  T2I_FONT=/path/to/Times\\ New\\ Roman.ttf python render/check_parity.py [--text file.txt]
"""
import argparse, hashlib, os, sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paginate  # noqa: E402
import render_fast as F  # noqa: E402
import render_reference as R  # noqa: E402


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--text"); a = ap.parse_args()
    text = open(a.text).read() if a.text else ("The quick brown fox jumps over the lazy dog; justified lines, collapsed   whitespace\n\nand Lanczos downsampling. " * 60)
    fp = F.font_path(); h = hashlib.sha256(open(fp, "rb").read()).hexdigest()
    print(f"font {fp}\n  sha256 {h} ({'matches the paper' if h == F.FONT_SHA256 else 'differs from the paper: images will not be bit-identical'})")
    ok = True
    for fs, w in sorted(set(paginate.WORKING_POINTS.values())):
        a_, _ = F.render_fixed_width_fast(text, fs, w); b_, info = R.render_fixed_width(text, fs, w)
        a8 = np.asarray(a_.convert("RGB")).astype(int); b8 = np.asarray(b_.convert("RGB")).astype(int)
        same = a8.shape == b8.shape and int(np.abs(a8 - b8).max()) == 0; ok &= same
        print(f"  {fs:2d}px / {w:4d}px  {info['lines']:3d} lines  {'identical' if same else 'MISMATCH'}")
        a2, _ = F.render_fixed_width_fast(text, fs, w, workers=4)
        same2 = np.array_equal(np.asarray(a2), np.asarray(a_)); ok &= same2
        print(f"      parallel strips {'identical' if same2 else 'MISMATCH'}")
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
