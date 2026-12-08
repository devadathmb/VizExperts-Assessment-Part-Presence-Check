"""Phase 5: final screenshots. Real photo | CAD render, plus a table underneath.

Run phase3 and phase4 first.   python src/phase5_screens.py data/caseA
"""
import argparse, csv, os
import cv2
import numpy as np
from phase0_inventory import load_mask, find_one
from regions import kept_binary

COLOURS = {"PRESENT": (0, 200, 0), "ALTERED": (0, 165, 255), "ABSENT": (0, 0, 255)}  # BGR
FONT = cv2.FONT_HERSHEY_SIMPLEX
PANEL_W = 1000


def read_csv(path):
    with open(path, newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def overlaps(a, b):
    return a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3]


def free_spot(box, size, taken, shape):
    """First position around the part where the label covers no other label."""
    x0, y0, x1, y1 = box
    w, h = size
    for gap in range(6, 200, 12):
        for x, y in ((x0 - w - gap, y0), (x1 + gap, y0), (x0, y0 - h - gap), (x0, y1 + gap),
                     (x0 - w - gap, y1 - h), (x1 + gap, y1 - h)):
            r = (x, y, x + w, y + h)
            inside = x >= 0 and y >= 0 and r[2] <= shape[1] and r[3] <= shape[0]
            if inside and not any(overlaps(r, t) for t in taken):
                return r
    return (x0, y0, x0 + w, y0 + h)


def annotate(img, regions, status, crop):
    """Crop to the object, enlarge, draw coloured outlines and ID labels."""
    x, y, w, h = crop
    s = PANEL_W / w
    out = cv2.resize(img[y:y + h, x:x + w], (PANEL_W, int(h * s)), interpolation=cv2.INTER_AREA)
    boxes = {}
    for pid, binary in regions.items():
        small = cv2.resize(binary[y:y + h, x:x + w], (out.shape[1], out.shape[0]),
                           interpolation=cv2.INTER_NEAREST)
        cnts, _ = cv2.findContours(small, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cnts, -1, COLOURS[status[pid]], 3)
        bx, by, bw, bh = cv2.boundingRect(small)
        boxes[pid] = (bx, by, bx + bw, by + bh)
    taken = list(boxes.values())                       # labels must not hide parts
    for pid, box in boxes.items():
        (tw, th), _ = cv2.getTextSize(str(pid), FONT, 0.6, 2)
        r = free_spot(box, (tw + 8, th + 10), taken, out.shape)
        taken.append(r)
        centre = ((box[0] + box[2]) // 2, (box[1] + box[3]) // 2)
        cv2.line(out, ((r[0] + r[2]) // 2, (r[1] + r[3]) // 2), centre, COLOURS[status[pid]], 1)
        cv2.rectangle(out, r[:2], r[2:], (0, 0, 0), -1)
        cv2.putText(out, str(pid), (r[0] + 4, r[3] - 5), FONT, 0.6, COLOURS[status[pid]], 2)
    return out


def text(img, s, x, y, colour=(255, 255, 255), scale=0.6):
    cv2.putText(img, s, (x, y), FONT, scale, colour, 1, cv2.LINE_AA)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()
    case = os.path.basename(os.path.normpath(args.case_dir))
    mask = load_mask(find_one(args.case_dir, ["Mask*.bmp", "Mask*.png"]))
    cad = cv2.imread(os.path.join(args.case_dir, "FG_00.png"))
    final = read_csv(os.path.join(args.out_dir, f"{case}_final_table.csv"))
    cues = {(r["image"], r["id"]): r for r in read_csv(os.path.join(args.out_dir, f"{case}_results.csv"))}

    ys, xs = np.nonzero(mask)                          # object area plus a margin
    x0, y0 = max(xs.min() - 150, 0), max(ys.min() - 150, 0)
    x1, y1 = min(xs.max() + 150, mask.shape[1]), min(ys.max() + 150, mask.shape[0])
    crop = (int(x0), int(y0), int(x1 - x0), int(y1 - y0))

    for image in dict.fromkeys(r["image"] for r in final):
        rows = [r for r in final if r["image"] == image]
        judged = [r for r in rows if r["predicted"] in COLOURS]
        status = {int(r["id"]): r["predicted"] for r in judged}
        regions = {pid: kept_binary(mask, pid) for pid in status}
        real = cv2.imread(os.path.join(args.case_dir, image))
        top = np.hstack([annotate(real, regions, status, crop), annotate(cad, regions, status, crop)])

        table = np.zeros((170 + 28 * len(judged), top.shape[1], 3), np.uint8)
        text(table, "ALTERED counts as present (something is there, but it changed).",
             20, 135 + 28 * len(judged))
        if case == "caseA":
            text(table, "Part 27 is hard to see in the photo: treat its verdict as ambiguous.",
                 20, 160 + 28 * len(judged))
        text(table, f"{case} / {image}    left: real photo    right: CAD render", 20, 30, scale=0.8)
        for i, label in enumerate(COLOURS):
            n = sum(v == label for v in status.values())
            text(table, f"{label}: {n}", 20 + 200 * i, 62, COLOURS[label], 0.7)
        text(table, f"NOT JUDGED (hidden / too small / body): {len(rows) - len(judged)}", 640, 62)
        cols = (20, 90, 640, 800, 920, 1040)
        for x, head in zip(cols, ("ID", "name", "verdict", "edge_d", "diff", "shape (info only)")):
            text(table, head, x, 96, (180, 180, 180))
        for i, r in enumerate(judged):
            c = cues[(image, r["id"])]
            values = (r["id"], r["name"], r["predicted"], c["mean_edge_dist"],
                      c["diff_vs_ref"] or "-", r["shape"])
            for x, v in zip(cols, values):
                text(table, v, x, 126 + 28 * i, COLOURS[r["predicted"]])

        out = os.path.join(args.out_dir, f"{case}_{os.path.splitext(image)[0]}_final.png")
        cv2.imwrite(out, np.vstack([top, table]))
        print("wrote", out)


if __name__ == "__main__":
    main()