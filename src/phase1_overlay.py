"""Phase 1: check how well the CAD mask lines up with a real photo.

Usage (from project root):
    python src/phase1_overlay.py data/caseA --real BG_00.png BG_00_TestImage.png
    python src/phase1_overlay.py data/caseB

For every real image it writes outputs/<case>_<image>_overlay.png (part outlines
drawn on the photo). For caseA-style folders with several photos it also prints
how far each photo has moved relative to the first one (phase correlation).
"""
import argparse
import os
import cv2
import numpy as np

from phase0_inventory import load_parts, load_mask, find_one

OK, TINY, HIDDEN = "ok", "tiny", "hidden"


def draw_overlay(real_bgr, mask, parts, min_area=500):
    """Draw each part's outline: green = big enough to judge, yellow = tiny."""
    out = real_bgr.copy()
    for pid in parts:
        binary = (mask == pid).astype(np.uint8)
        area = int(binary.sum())
        if area == 0:
            continue
        contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        colour = (0, 255, 0) if area >= min_area else (0, 255, 255)  # BGR
        cv2.drawContours(out, contours, -1, colour, 3)
        x, y, w, h = cv2.boundingRect(binary)
        cv2.putText(out, str(pid), (x, max(y - 6, 20)), cv2.FONT_HERSHEY_SIMPLEX,
                    1.0, (0, 0, 255), 3)
    return out


def shift_between(ref_bgr, other_bgr, box):
    """(dx, dy, response) of 'other' relative to 'ref' inside box=(x,y,w,h)."""
    x, y, w, h = box
    a = cv2.cvtColor(ref_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).astype(np.float32)
    b = cv2.cvtColor(other_bgr[y:y + h, x:x + w], cv2.COLOR_BGR2GRAY).astype(np.float32)
    win = cv2.createHanningWindow(a.shape[::-1], cv2.CV_32F)
    (dx, dy), resp = cv2.phaseCorrelate(a, b, win)
    return dx, dy, resp


def save_small(img, path, max_side=1600):
    s = max_side / max(img.shape[:2])
    cv2.imwrite(path, cv2.resize(img, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    ap.add_argument("--real", nargs="+", default=["BG_00.png"])
    ap.add_argument("--min-area", type=int, default=500)
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    parts = load_parts(find_one(args.case_dir, ["*.json"]))
    mask = load_mask(find_one(args.case_dir, ["Mask*.bmp", "Mask*.png"]))
    case = os.path.basename(os.path.normpath(args.case_dir))
    os.makedirs(args.out_dir, exist_ok=True)

    ys, xs = np.nonzero(mask)
    box = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min()), int(ys.max() - ys.min()))
    print(f"Part region in mask (x, y, w, h): {box}")

    ref = None
    for name in args.real:
        img = cv2.imread(os.path.join(args.case_dir, name), cv2.IMREAD_COLOR)
        if img is None:
            print(f"!! could not read {name}")
            continue
        if img.shape[:2] != mask.shape:
            print(f"!! {name}: size {img.shape[:2]} differs from mask {mask.shape}")
            continue
        out_path = os.path.join(args.out_dir, f"{case}_{os.path.splitext(name)[0]}_overlay.png")
        save_small(draw_overlay(img, mask, parts, args.min_area), out_path)
        line = f"{name}: wrote {out_path}"
        if ref is None:
            ref = img
        else:
            dx, dy, resp = shift_between(ref, img, box)
            line += f" | shift vs {args.real[0]}: dx={dx:+.2f}px dy={dy:+.2f}px (confidence {resp:.2f})"
        print(line)


if __name__ == "__main__":
    main()
