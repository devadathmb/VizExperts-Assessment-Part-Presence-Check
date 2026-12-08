"""Phase 4: add a CAD-vs-real shape score and build the results table.

Run phase3_classify.py first. This script does NOT change its verdicts.

Usage (from project root):
    python src/phase4_table.py data/caseA
    python src/phase4_table.py data/caseB
"""
import argparse, csv, os
import cv2
import numpy as np
from phase0_inventory import load_parts, load_mask, find_one
from regions import kept_binary, largest_blob_area

# Ground truth as read by eye from the photos (the brief gives none).
# Anything not listed is expected PRESENT.
EXPECTED = {
    "caseA": {
        "BG_00.png": {},
        "BG_00_TestImage.png": {10: "ABSENT", 24: "ABSENT"},
        "BG_00_TestImage2.png": {10: "ALTERED", 24: "ALTERED"},
        "BG_00_TestImage3.png": {25: "ALTERED"},
    },
    "caseB": {"BG_00.png": {30: "ABSENT", 31: "ABSENT"}},
}
AMBIGUOUS = {"caseA": {27}, "caseB": set()}   # hard to see by eye: not scored


def crop_box(binary, pad=1.3):
    """Square (x, y, side) around the part's biggest blob, with some margin."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    i = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    x, y, w, h = stats[i, :4]
    side = int(max(w, h) * pad)
    return int(x + w / 2 - side / 2), int(y + h / 2 - side / 2), side


def hog_vector(img_bgr, box):
    """Describe the edge directions inside the box (colour is thrown away)."""
    x, y, side = box
    p = side  # padding so that crops near the image border still work
    padded = cv2.copyMakeBorder(img_bgr, p, p, p, p, cv2.BORDER_REPLICATE)
    crop = padded[y + p:y + p + side, x + p:x + p + side]
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    gray = cv2.resize(gray, (128, 128), interpolation=cv2.INTER_AREA)
    return edge_histogram(gray)


def edge_histogram(gray, cell=16, bins=9):
    """Small HOG written in NumPy: edge directions per cell, weighted by strength."""
    g = gray.astype(np.float32)
    gx = cv2.Sobel(g, cv2.CV_32F, 1, 0, ksize=1)       # left-right brightness change
    gy = cv2.Sobel(g, cv2.CV_32F, 0, 1, ksize=1)       # up-down brightness change
    strength, angle = cv2.cartToPolar(gx, gy, angleInDegrees=True)
    which = ((angle % 180) / (180 / bins)).astype(int) % bins   # 0-180: polarity ignored
    n = g.shape[0] // cell                              # 128 / 16 = 8 cells per side
    hist = np.zeros((n, n, bins), np.float32)
    for row in range(n):
        for col in range(n):
            sl = (slice(row * cell, (row + 1) * cell), slice(col * cell, (col + 1) * cell))
            hist[row, col] = np.bincount(which[sl].ravel(), strength[sl].ravel(), minlength=bins)
    blocks = []
    for row in range(n - 1):                            # normalise 2x2 groups of cells,
        for col in range(n - 1):                        # so contrast matters less
            v = hist[row:row + 2, col:col + 2].ravel()
            blocks.append(v / np.sqrt((v ** 2).sum() + 1.0))
    return np.concatenate(blocks)


def cosine(a, b):
    """1.0 = same edge pattern, 0 = nothing in common."""
    return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-9))


def read_image(path):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"could not read {path}")
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    ap.add_argument("--cad", default="FG_00.png")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    case = os.path.basename(os.path.normpath(args.case_dir))
    parts = load_parts(find_one(args.case_dir, ["*.json"]))
    mask = load_mask(find_one(args.case_dir, ["Mask*.bmp", "Mask*.png"]))
    cad = read_image(os.path.join(args.case_dir, args.cad))
    if cad.shape[:2] != mask.shape:
        raise ValueError("CAD render and mask have different sizes")

    with open(os.path.join(args.out_dir, f"{case}_results.csv"), newline="", encoding="utf-8") as f:
        phase3 = {(r["image"], int(r["id"])): r for r in csv.DictReader(f)}
    images = list(dict.fromkeys(image for image, _ in phase3))   # keep run order

    rows, correct, scored = [], 0, 0
    for image in images:
        if image not in EXPECTED[case]:
            raise KeyError(f"add ground truth for {image} to EXPECTED")
        real = read_image(os.path.join(args.case_dir, image))
        print(f"\n== {case} / {image}")
        print(f"{'ID':>3} {'expected':<10} {'predicted':<10} {'shape':>6}  result")
        for pid, name in sorted(parts.items()):      # EVERY part in the JSON
            r = phase3.get((image, pid))
            if r is None:
                area = int((mask == pid).sum())
                why = ("not visible in mask" if area == 0 else
                       "too large (body)" if largest_blob_area(kept_binary(mask, pid)) > 100000 else
                       "too small to judge")
                rows.append(dict(image=image, id=pid, name=name, expected="", predicted="NOT JUDGED",
                                 answer="NOT JUDGED", shape="", result="", note=why))
                continue
            box = crop_box(kept_binary(mask, pid))
            shape = cosine(hog_vector(cad, box), hog_vector(real, box))
            predicted = r["status"]
            if pid in AMBIGUOUS[case]:
                expected, result = "AMBIGUOUS", "not scored"
            else:
                expected = EXPECTED[case][image].get(pid, "PRESENT")
                result = "OK" if predicted == expected else "WRONG"
                scored += 1
                correct += result == "OK"
            # The assignment asks present/absent; ALTERED still means something is there.
            answer = "ABSENT" if predicted == "ABSENT" else "PRESENT"
            rows.append(dict(image=image, id=pid, name=name, expected=expected, predicted=predicted,
                             answer=answer, shape=round(shape, 2), result=result, note=""))
            print(f"{pid:>3} {expected:<10} {predicted:<10} {shape:>6.2f}  {result}")

    out = os.path.join(args.out_dir, f"{case}_final_table.csv")
    with open(out, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"\nAgreement with by-eye labels: {correct}/{scored} (tuned on these images, not a test score)")
    print("wrote", out)


if __name__ == "__main__":
    main()