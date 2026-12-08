"""Phase 2: per-part blobs + local offset between CAD outline and real photo.

Usage:
    python src/phase2_regions.py data/caseA --real BG_00.png --parts 6 7 8 9 10 22 23 24 25 26
    python src/phase2_regions.py data/caseA --real BG_00_TestImage.png --parts 10 24
"""
import argparse, os
import cv2
import numpy as np
from phase0_inventory import load_parts, load_mask, find_one
from regions import part_components, edge_distance_map, outline_points, best_shift


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    ap.add_argument("--real", default="BG_00.png")
    ap.add_argument("--parts", nargs="*", type=int, help="IDs to process (default: all with area>=500)")
    ap.add_argument("--search", type=int, default=60)
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    parts = load_parts(find_one(args.case_dir, ["*.json"]))
    mask = load_mask(find_one(args.case_dir, ["Mask*.bmp", "Mask*.png"]))
    real = cv2.imread(os.path.join(args.case_dir, args.real), cv2.IMREAD_COLOR)
    dist_map = edge_distance_map(real)

    ids = args.parts or [p for p in sorted(parts) if (mask == p).sum() >= 500]
    vis = real.copy()
    print(f"{'ID':>3} {'name':<42} {'blobs':>5} {'dx':>4} {'dy':>4} {'mean_d':>7} {'supp0':>6} {'supp':>6}")
    for pid in ids:
        comps = part_components(mask, pid)
        pts = outline_points(mask, pid)
        if pts is None:
            print(f"{pid:>3} {parts[pid]:<42} {len(comps):>5}  (no outline)")
            continue
        r = best_shift(dist_map, pts, args.search)
        print(f"{pid:>3} {parts[pid]:<42} {len(comps):>5} {r['dx']:>4} {r['dy']:>4} "
              f"{r['mean_dist']:>7.1f} {r['support0']:>6.2f} {r['support']:>6.2f}")
        shifted = (pts + [r["dx"], r["dy"]]).astype(np.int32)
        cv2.polylines(vis, [pts.astype(np.int32)], False, (0, 0, 255), 2)   # CAD as given: red
        cv2.polylines(vis, [shifted], False, (0, 255, 0), 2)                # after shift: green
    case = os.path.basename(os.path.normpath(args.case_dir))
    out = os.path.join(args.out_dir, f"{case}_{os.path.splitext(args.real)[0]}_refined.png")
    os.makedirs(args.out_dir, exist_ok=True)
    s = 1600 / max(vis.shape[:2])
    cv2.imwrite(out, cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
    print("wrote", out)


if __name__ == "__main__":
    main()