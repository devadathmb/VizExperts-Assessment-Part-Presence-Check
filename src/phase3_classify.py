"""Phase 3: classify each judged part as PRESENT, ALTERED or ABSENT.

Two modes
  reference mode (--reference BG_00.png): the reference photo shows every part in
      place and was taken from the same view. A part that looks the same as in the
      reference is PRESENT. A part that changed is ABSENT if no part-like edges are
      left there, otherwise ALTERED (something is there but it is not the same).
  peer mode (no --reference): no clean photo exists, so parts of the same type
      (same name without the number) are compared with each other. ALTERED cannot
      be decided in this mode.

Usage:
    python src/phase3_classify.py data/caseA --reference BG_00.png --real BG_00_TestImage.png BG_00_TestImage2.png BG_00_TestImage3.png
    python src/phase3_classify.py data/caseB --real BG_00.png --parts 28 29 30 31
"""
import argparse, csv, os, re
import cv2
import numpy as np
from phase0_inventory import load_parts, load_mask, find_one
from regions import kept_binary, outline_points_from_binary, edge_distance_map, best_shift, largest_blob_area

COLOURS = {"PRESENT": (0, 200, 0), "ALTERED": (0, 165, 255), "ABSENT": (0, 0, 255)}  # BGR


def blurred_gray(img):
    return cv2.GaussianBlur(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32), (0, 0), 2)


def group_of(name):
    return re.sub(r"[\d_\-\s\.]+$", "", name)           # "Bolts_M8_3" -> "Bolts_M8"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    ap.add_argument("--real", nargs="+", required=True)
    ap.add_argument("--reference", default=None)
    ap.add_argument("--parts", nargs="*", type=int)
    ap.add_argument("--min-area", type=int, default=700)
    ap.add_argument("--max-area", type=int, default=100000)
    ap.add_argument("--diff-thr", type=float, default=5.0, help="mean gray change that counts as 'changed'")
    ap.add_argument("--absent-ratio", type=float, default=2.5)
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    parts = load_parts(find_one(args.case_dir, ["*.json"]))
    mask = load_mask(find_one(args.case_dir, ["Mask*.bmp", "Mask*.png"]))
    case = os.path.basename(os.path.normpath(args.case_dir))
    os.makedirs(args.out_dir, exist_ok=True)

    regions = {}
    for pid in (args.parts or sorted(parts)):
        b = kept_binary(mask, pid)
        if args.min_area <= largest_blob_area(b) <= args.max_area:   # one solid blob, not specks
            regions[pid] = b
    print("Judged parts:", sorted(regions))
    grow = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (31, 31))

    ref_img = ref_gray = ref_md = None
    if args.reference:
        ref_img = cv2.imread(os.path.join(args.case_dir, args.reference), cv2.IMREAD_COLOR)
        ref_gray = blurred_gray(ref_img)
        dm = edge_distance_map(ref_img)
        ref_md = {p: best_shift(dm, outline_points_from_binary(b))["mean_dist"] for p, b in regions.items()}

    rows = []
    for name in args.real:
        img = cv2.imread(os.path.join(args.case_dir, name), cv2.IMREAD_COLOR)
        dm = edge_distance_map(img)
        gray = blurred_gray(img) if ref_gray is not None else None
        res = {}
        for pid, b in regions.items():
            md = best_shift(dm, outline_points_from_binary(b))["mean_dist"]
            diff = None
            if gray is not None:
                reg = cv2.dilate(b, grow) > 0
                diff = float(np.abs(gray - ref_gray)[reg].mean())
            res[pid] = dict(md=md, diff=diff)
        # ---- decide ----
        for pid, r in res.items():
            if ref_gray is not None:
                if r["diff"] < args.diff_thr:
                    status = "PRESENT"
                elif r["md"] > 30 and r["md"] >= args.absent_ratio * ref_md[pid]:
                    status = "ABSENT"
                else:
                    status = "ALTERED"
            else:
                peers = [res[q]["md"] for q in res if group_of(parts[q]) == group_of(parts[pid])]
                base = min(peers)
                status = "ABSENT" if (len(peers) >= 2 and r["md"] >= 2 * base and r["md"] - base >= 4) else "PRESENT"
            r["status"] = status
            rows.append(dict(image=name, id=pid, name=parts[pid], mean_edge_dist=round(r["md"], 1),
                             diff_vs_ref="" if r["diff"] is None else round(r["diff"], 1), status=status))
        # ---- print + draw ----
        print(f"\n== {name}")
        print(f"{'ID':>3} {'name':<42} {'edge_d':>7} {'diff':>6}  status")
        vis = img.copy()
        for pid, r in res.items():
            d = "-" if r["diff"] is None else f"{r['diff']:.1f}"
            print(f"{pid:>3} {parts[pid]:<42} {r['md']:>7.1f} {d:>6}  {r['status']}")
            cnts, _ = cv2.findContours(regions[pid], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
            cv2.drawContours(vis, cnts, -1, COLOURS[r["status"]], 6)
            x, y, w, h = cv2.boundingRect(regions[pid])
            cv2.putText(vis, f"{pid} {r['status']}", (x, max(y - 10, 30)), cv2.FONT_HERSHEY_SIMPLEX,
                        1.6, COLOURS[r["status"]], 4)
        out = os.path.join(args.out_dir, f"{case}_{os.path.splitext(name)[0]}_result.png")
        s = 1600 / max(vis.shape[:2])
        cv2.imwrite(out, cv2.resize(vis, None, fx=s, fy=s, interpolation=cv2.INTER_AREA))
        print("wrote", out)

    csv_path = os.path.join(args.out_dir, f"{case}_results.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print("wrote", csv_path)


if __name__ == "__main__":
    main()