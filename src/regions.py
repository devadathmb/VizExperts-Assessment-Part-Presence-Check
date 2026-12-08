"""Phase 2 helpers: turn a part ID into image regions and find its local offset.

A part can be made of several separate blobs (e.g. one on each side of the box),
so we work with connected components instead of one centroid per part.
"""
import cv2
import numpy as np


def part_components(mask, pid, min_comp_area=30):
    """List of dicts (one per separate blob) for part `pid`: area, centroid, bbox."""
    binary = (mask == pid).astype(np.uint8)
    n, labels, stats, cents = cv2.connectedComponentsWithStats(binary, connectivity=8)
    comps = []
    for i in range(1, n):                      # label 0 is the background
        x, y, w, h, area = stats[i]
        if area >= min_comp_area:
            comps.append(dict(area=int(area), cx=float(cents[i][0]), cy=float(cents[i][1]),
                              bbox=(int(x), int(y), int(w), int(h))))
    return sorted(comps, key=lambda c: -c["area"])


def grown_region(mask, pid, grow_px=40):
    """Binary region of the part, dilated by grow_px to absorb small CAD offsets."""
    binary = (mask == pid).astype(np.uint8)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * grow_px + 1, 2 * grow_px + 1))
    return cv2.dilate(binary, k)


def edge_distance_map(real_bgr):
    """For every pixel: distance (px) to the nearest real-image edge."""
    gray = cv2.GaussianBlur(cv2.cvtColor(real_bgr, cv2.COLOR_BGR2GRAY), (5, 5), 0)
    edges = cv2.Canny(gray, 40, 120)
    return cv2.distanceTransform(255 - edges, cv2.DIST_L2, 3)


def outline_points(mask, pid, max_pts=500):
    """Points (x, y) along the outline of the part's biggest blobs."""
    binary = (mask == pid).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if len(c) >= 20]
    if not contours:
        return None
    pts = np.vstack([c.reshape(-1, 2) for c in contours])
    step = max(1, len(pts) // max_pts)
    return pts[::step]


def best_shift(dist_map, pts, search_px=60, step=2, near_px=4):
    """Slide the CAD outline around; keep the shift where it hugs real edges best.

    Returns dict: dx, dy, mean_dist (px, lower = better), support (share of outline
    points within near_px of a real edge, higher = better), support0 (same, no shift).
    """
    h, w = dist_map.shape
    xs, ys = pts[:, 0], pts[:, 1]
    best = None
    for dy in range(-search_px, search_px + 1, step):
        yy = np.clip(ys + dy, 0, h - 1)
        for dx in range(-search_px, search_px + 1, step):
            d = dist_map[yy, np.clip(xs + dx, 0, w - 1)]
            m = float(d.mean())
            if best is None or m < best["mean_dist"]:
                best = dict(dx=dx, dy=dy, mean_dist=m, support=float((d <= near_px).mean()))
    d0 = dist_map[np.clip(ys, 0, h - 1), np.clip(xs, 0, w - 1)]
    best["support0"] = float((d0 <= near_px).mean())
    return best


def kept_binary(mask, pid, rel=0.10):
    """Binary mask of the part keeping only blobs >= rel * its largest blob.

    Drops the few-pixel specks the renderer leaves behind (they would otherwise
    point at places where the part is not).
    """
    binary = (mask == pid).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    if n <= 1:
        return binary
    biggest = stats[1:, cv2.CC_STAT_AREA].max()
    keep = [i for i in range(1, n) if stats[i, cv2.CC_STAT_AREA] >= rel * biggest]
    return np.isin(labels, keep).astype(np.uint8)


def outline_points_from_binary(binary, max_pts=500):
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    contours = [c for c in contours if len(c) >= 20]
    if not contours:
        return None
    pts = np.vstack([c.reshape(-1, 2) for c in contours])
    return pts[::max(1, len(pts) // max_pts)]


def largest_blob_area(binary):
    """Pixel area of the biggest connected blob (0 if empty)."""
    n, _, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
    return int(stats[1:, cv2.CC_STAT_AREA].max()) if n > 1 else 0