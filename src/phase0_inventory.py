import argparse
import csv
import glob
import json
import os

import numpy as np
from PIL import Image, ImageDraw


def load_parts(json_path):
    with open(json_path, encoding="utf-8") as f:
        data = json.load(f)
    entries = data[next(iter(data))]
    return {e["StencilValue"]: e["Name"] for e in entries}


def load_mask(mask_path):
    arr = np.array(Image.open(mask_path).convert("RGB"))
    return arr[..., 0]


def find_one(folder, patterns):
    for p in patterns:
        hits = sorted(glob.glob(os.path.join(folder, p)))
        if hits:
            return hits[0]
    raise FileNotFoundError(f"None of {patterns} found in {folder}")


def make_preview(mask, rows, out_path, max_side=1400):
    rng = np.random.default_rng(7)
    palette = rng.integers(60, 255, size=(256, 3), dtype=np.uint8)
    palette[0] = 0
    img = Image.fromarray(palette[mask])
    scale = max_side / max(img.size)
    img = img.resize((int(img.width * scale), int(img.height * scale)), Image.NEAREST)
    d = ImageDraw.Draw(img)
    for r in rows:
        if r["area"] > 0:
            d.text((r["cx"] * scale - 6, r["cy"] * scale - 6), str(r["id"]), fill=(255, 255, 255))
    img.save(out_path)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("case_dir")
    ap.add_argument("--min-area", type=int, default=500)
    ap.add_argument("--out-dir", default="outputs")
    args = ap.parse_args()

    json_path = find_one(args.case_dir, ["*.json"])
    mask_path = find_one(args.case_dir, ["Mask*.bmp", "Mask*.png"])
    parts = load_parts(json_path)
    mask = load_mask(mask_path)

    print(f"JSON : {json_path} ({len(parts)}) parts")
    print(f"Mask : {mask_path} shape = {mask.shape}")

    unknown = set(np.unique(mask).tolist()) - set(parts) - {0}
    if unknown:
        print(f"WARNING : mask has IDs not in JSON : {sorted(unknown)}")

    rows = []
    for pid, name in sorted(parts.items()):
        ys, xs = np.nonzero(mask == pid)
        area = len(xs)
        row = dict(id=pid, name=name, area=area, cx="", cy="", x0="", y0="", x1="", y1="")
        if area:
            row.update(cx=float(xs.mean()), cy=float(ys.mean()), x0=int(xs.min()), y0=int(ys.min()), x1=int(xs.max()), y1=int(ys.max()))
        row["status"] = "hidden" if area == 0 else ("tiny" if area < args.min_area else "ok")
        rows.append(row)

    os.makedirs(args.out_dir, exist_ok=True)
    case = os.path.basename(os.path.normpath(args.case_dir))
    csv_path = os.path.join(args.out_dir, f"{case}_inventory.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    make_preview(mask, rows, os.path.join(args.out_dir, f"{case}_mask_preview.png"))

    print(f"\n{'ID':>3}  {'name':<45} {'area':>8}  {'centroid':>14}  status")
    for r in rows:
        c = f"({r['cx']:.0f},{r['cy']:.0f})" if r["area"] else "-"
        print(f"{r['id']:>3}  {r['name']:<45} {r['area']:>8}  {c:>14}  {r['status']}")
    n = {s: sum(r['status'] == s for r in rows) for s in ("ok", "tiny", "hidden")}
    print(f"\nSummary: ok={n['ok']}  tiny={n['tiny']}  hidden={n['hidden']}  (total {len(rows)})")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
