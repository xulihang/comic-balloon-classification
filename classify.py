"""Comic speech-bubble shape classifier (BubblePop segmentation + OpenCV geometry).

Pipeline
--------
1. Segmentation: BubblePop UNet (../bubble-pop-main/model.pt) predicts a soft
   balloon mask.  A white border is added around the input so balloons that
   touch the crop edge still get context.
2. Per-instance cleanup: strip the tail (thin protrusion) so shape descriptors
   see the balloon BODY, not the pointer.
3. Geometry (OpenCV/numpy only): scale-free / rotation-free descriptors map a
   mask to one of 9 balloon types (see LABELS).

    python classify.py image.jpg [more images...]
    python classify.py --self-test            # accuracy on synth_data/
"""
from __future__ import annotations

import argparse
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

LABELS = ["oval", "tall", "rect", "rounded_rect", "wiggled", "cloud", "burst", "spiky", "polygon"]
LABEL_ZH = {
    "oval": "圆形/椭圆对话气泡",
    "tall": "细长竖椭圆气泡",
    "rect": "矩形/方形旁白框",
    "rounded_rect": "圆角矩形气泡（日漫竖排）",
    "wiggled": "不规则波浪边缘（颤抖/手绘）",
    "cloud": "云朵/思考气泡",
    "burst": "爆炸/锯齿喊叫气泡",
    "spiky": "放射/刺猬形气泡",
    "polygon": "棱角多边形气泡（机器人/电子音）",
}

DEFAULT_MODEL_DIR = Path(__file__).resolve().parent.parent / "bubble-pop-main"


@dataclass
class Bubble:
    mask: np.ndarray        # uint8 0/1, full image size
    score: float            # mean model probability
    bbox: tuple[int, int, int, int]  # x, y, w, h
    label: str = "oval"
    features: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Segmentation (BubblePop)
# ---------------------------------------------------------------------------
class Segmenter:
    HEIGHT, WIDTH = 1024, 768
    MEAN, STD = 0.449, 0.226

    def __init__(self, model_dir: Path = DEFAULT_MODEL_DIR, device: str = "cpu",
                 pad: int = 48, threshold: float = 0.5, min_area: int = 60,
                 min_score: float = 0.6):
        import torch  # lazy: geometry functions work without torch

        sys.path.insert(0, str(model_dir))
        from model import load_model  # type: ignore

        model, _ = load_model(model_dir / "model.pt")
        self.model = model.to(device).eval()
        self.device = device
        self.pad = pad
        self.threshold = threshold
        self.min_area = min_area
        self.min_score = min_score

    def _run(self, img_bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        import torch

        h, w = img_bgr.shape[:2]
        scale = min(self.WIDTH / w, self.HEIGHT / h)
        rw, rh = max(1, round(w * scale)), max(1, round(h * scale))
        px, py = (self.WIDTH - rw) // 2, (self.HEIGHT - rh) // 2
        gray = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
        interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
        rs = cv2.resize(gray, (rw, rh), interpolation=interp)
        canvas = np.full((self.HEIGHT, self.WIDTH), 255, np.uint8)
        canvas[py:py + rh, px:px + rw] = rs
        t = torch.from_numpy(canvas).float()[None, None] / 255.0
        with torch.inference_mode():
            p = self.model(((t - self.MEAN) / self.STD).to(self.device)).sigmoid()[0].cpu().numpy()
        m = cv2.resize(p[0, py:py + rh, px:px + rw], (w, h), interpolation=cv2.INTER_LINEAR)
        c = cv2.resize(p[2, py:py + rh, px:px + rw], (w, h), interpolation=cv2.INTER_LINEAR)
        return m, c

    def segment(self, img_bgr: np.ndarray) -> list[Bubble]:
        if self.pad > 0:
            padded = cv2.copyMakeBorder(img_bgr, self.pad, self.pad, self.pad, self.pad,
                                        cv2.BORDER_CONSTANT, value=(255, 255, 255))
        else:
            padded = img_bgr
        m, c = self._run(padded)
        if self.pad > 0:
            m = m[self.pad:-self.pad, self.pad:-self.pad]
            c = c[self.pad:-self.pad, self.pad:-self.pad]
        binary = (m >= self.threshold).astype(np.uint8)
        n, labels, stats, _ = cv2.connectedComponentsWithStats(binary, connectivity=8)
        out = []
        for i in range(1, n):
            area = int(stats[i, cv2.CC_STAT_AREA])
            if area < self.min_area:
                continue
            region = labels == i
            score = float((m[region].mean() + c[region].mean()) / 2)
            if score < self.min_score:
                continue
            x, y, w, h = (int(stats[i, cv2.CC_STAT_LEFT]), int(stats[i, cv2.CC_STAT_TOP]),
                          int(stats[i, cv2.CC_STAT_WIDTH]), int(stats[i, cv2.CC_STAT_HEIGHT]))
            out.append(Bubble(region.astype(np.uint8), score, (x, y, w, h)))
        return out


# ---------------------------------------------------------------------------
# Tail removal
# ---------------------------------------------------------------------------
def strip_tail(mask: np.ndarray) -> tuple[np.ndarray, float]:
    """Remove thin protrusions (speech tails) from a balloon mask.

    Morphological opening with a disk larger than the tail width drops the
    pointer but rounds the body corners too; those rounded regions are then
    restored by growing back inside the original mask, but only where the
    region is "fat" (distance transform > opening radius * 0.5), so the tail
    neck never regrows.

    Returns (body_mask, tail_area_fraction).
    """
    m = (mask > 0).astype(np.uint8)
    ys, xs = np.where(m)
    if len(xs) == 0:
        return m, 0.0
    w, h = xs.max() - xs.min() + 1, ys.max() - ys.min() + 1
    r = max(3, int(round(min(w, h) * 0.06)))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))
    dist = cv2.distanceTransform(m, cv2.DIST_L2, 5)
    opened = cv2.morphologyEx(m, cv2.MORPH_OPEN, k)
    if opened.sum() == 0:
        return m, 0.0
    # reconstruct: keep original pixels connected to the opened core whose
    # distance to background is at least half the opening radius
    fat = ((dist >= max(2.0, r * 0.5)).astype(np.uint8))
    rec = cv2.bitwise_and(m, fat)
    rec = cv2.bitwise_or(rec, opened)
    # keep the largest component only
    n, lab, stats, _ = cv2.connectedComponentsWithStats(rec, connectivity=8)
    if n <= 1:
        return m, 0.0
    keep = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    body = (lab == keep).astype(np.uint8)
    if body.sum() < 0.5 * m.sum():   # safety: don't destroy the mask
        return m, 0.0
    tail_frac = 1.0 - body.sum() / max(m.sum(), 1)
    return body, float(tail_frac)


# ---------------------------------------------------------------------------
# Geometry features
# ---------------------------------------------------------------------------
def _resample_closed(pts: np.ndarray, n: int) -> np.ndarray:
    """Resample a closed polyline to n arc-length-even points."""
    p = pts.reshape(-1, 2).astype(np.float64)
    d = np.sqrt(((np.roll(p, -1, 0) - p) ** 2).sum(1))
    s = np.concatenate([[0], np.cumsum(d)])
    t = np.linspace(0, s[-1], n, endpoint=False)
    x = np.interp(t, s, np.concatenate([p[:, 0], p[:1, 0]]))
    y = np.interp(t, s, np.concatenate([p[:, 1], p[:1, 1]]))
    return np.stack([x, y], axis=1)


def _curvature_stats(contour: np.ndarray) -> dict:
    """Smooth the contour and measure how fast the turning angle changes.

    turnw[i] = signed angle between the chord (p[i-w] -> p[i]) and the chord
    (p[i] -> p[i+w]) in degrees.  curv_var = mean |diff(turnw)| is the key
    'jaggedness' signal: smooth curves ~0.6, hand-drawn wobble ~1.5,
    scalloped clouds ~3, sharp burst spikes ~4.5.
    """
    p = _resample_closed(contour, 512)
    ker = cv2.getGaussianKernel(7, 7 / 3.0).ravel()
    pad = 7
    px = np.convolve(np.concatenate([p[-pad:, 0], p[:, 0], p[:pad, 0]]), ker, "same")[pad:-pad]
    py = np.convolve(np.concatenate([p[-pad:, 1], p[:, 1], p[:pad, 1]]), ker, "same")[pad:-pad]
    p = np.stack([px, py], axis=1)
    w = 16
    fwd = np.roll(p, -w, axis=0) - p            # p[i-w] - p[i]
    bwd = p - np.roll(p, w, axis=0)             # p[i] - p[i+w]
    chord = np.roll(p, -w, axis=0) - np.roll(p, w, axis=0)
    cross = fwd[:, 0] * bwd[:, 1] - fwd[:, 1] * bwd[:, 0]
    dot = (fwd * chord).sum(1)
    sa = np.sum(p[:, 0] * np.roll(p, -1, 0)[:, 1] - np.roll(p, -1, 0)[:, 0] * p[:, 1])
    sgn = 1.0 if sa > 0 else -1.0
    turnw = np.degrees(np.arctan2(cross, dot)) * sgn
    return {
        "curv_var": float(np.abs(np.diff(turnw)).mean()),
        "straight_frac": float((np.abs(turnw) <= 2).mean()),
    }


def geometric_features(mask: np.ndarray) -> dict:
    """Shape descriptors for a tail-stripped balloon body mask."""
    cs, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return {}
    c = max(cs, key=cv2.contourArea)
    per = float(cv2.arcLength(c, True))
    area = float(cv2.contourArea(c))
    if area < 20 or per < 10:
        return {}
    hull = cv2.convexHull(c)
    hull_area = float(cv2.contourArea(hull)) or 1.0
    hull_per = float(cv2.arcLength(hull, True)) or 1.0
    f = {
        "area": area,
        "solidity": area / hull_area,
        "roughness": per / hull_per,
    }
    rw, rh = cv2.minAreaRect(c)[1]
    f["extent"] = area / (rw * rh + 1e-9)
    pts = c.reshape(-1, 2).astype(np.float64)
    cov = np.cov(pts.T)
    ev = np.linalg.eigvalsh(cov)
    f["pca"] = float(np.sqrt(max(ev[-1], 1e-9) / max(ev[0], 1e-9)))
    f.update(_curvature_stats(c))

    # polygon approximation at 4 scales: vertex counts, concave vertex counts,
    # corner turning angles, and concave-vertex depth (normalised by area)
    for tag, eps in (("vf", 0.003), ("f", 0.006), ("m", 0.012), ("c", 0.025)):
        ap = cv2.approxPolyDP(c, eps * per, True).reshape(-1, 2).astype(np.float64)
        n = len(ap)
        if n < 3:
            f.update({f"n_{tag}": n, f"conc_{tag}": 0, f"turn_{tag}": 0.0,
                      f"elen_{tag}": 0.0, f"cd_{tag}": 0.0})
            continue
        nxt = np.roll(ap, -1, axis=0)
        prv = np.roll(ap, 1, axis=0)
        e1 = ap - prv
        e2 = nxt - ap
        la = np.linalg.norm(e1, axis=1) + 1e-9
        lb = np.linalg.norm(e2, axis=1) + 1e-9
        turn = np.degrees(np.arccos(np.clip((e1 * e2).sum(1) / (la * lb), -1, 1)))
        cross = e1[:, 0] * e2[:, 1] - e1[:, 1] * e2[:, 0]
        sa = np.sum(ap[:, 0] * nxt[:, 1] - nxt[:, 0] * ap[:, 1])
        concave = (cross * sa) < 0
        cd = float(np.mean(np.abs(cross[concave]) / area)) if concave.any() else 0.0
        f[f"n_{tag}"] = n
        f[f"conc_{tag}"] = int(concave.sum())
        f[f"turn_{tag}"] = float(np.median(turn))
        f[f"elen_{tag}"] = float(np.mean(np.linalg.norm(nxt - ap, axis=1)) / math.sqrt(area) * 100)
        f[f"cd_{tag}"] = cd
    return f


# ---------------------------------------------------------------------------
# Rule-based classification
# ---------------------------------------------------------------------------
def classify_features(f: dict) -> str:
    """Map geometric features to a balloon type label (rule cascade)."""
    if not f:
        return "oval"
    # 1. rectangle: sharp 90-degree corners, fills its rotated bounding box
    if f["extent"] >= 0.94 and f["straight_frac"] >= 0.5 and f["n_m"] <= 5:
        return "rect"
    # 2. tall ellipse: elongated & smooth
    if f["pca"] >= 1.3 and f["curv_var"] < 0.95 and f["straight_frac"] < 0.3:
        return "tall"
    # 3. box family (rounded rectangle / angular polygon): long straight runs.
    #    Wide, corner-rounded bubbles may show fewer straight runs but still
    #    fill their bounding box well (extent >= 0.86) -> rounded_rect.
    if f["curv_var"] < 1.15 and (f["straight_frac"] >= 0.3 or
                                 (f["straight_frac"] >= 0.18 and f["extent"] >= 0.86)):
        if f["extent"] >= 0.80 or f["turn_m"] <= 50:
            return "rounded_rect"
        return "polygon"
    # 4. strongly jagged: cloud (rounded lobes) vs burst (sharp teeth)
    if f["curv_var"] >= 2.2:
        if f["solidity"] < 0.86 or f["curv_var"] >= 3.2:
            return "burst"
        return "cloud"
    # 5. smooth low-curvature curve: oval; straight stretches (but not enough
    #    to be a box) mean a hand-drawn soft-cornered bubble -> wiggled
    if f["curv_var"] < 0.95:
        return "wiggled" if f["straight_frac"] >= 0.15 else "oval"
    # 6. moderate: spiky (dense shallow teeth) vs wiggled (fewer, deeper waves)
    if f["n_vf"] >= 36 and f["solidity"] >= 0.95:
        return "spiky"
    return "wiggled"


def classify_mask(mask: np.ndarray, strip: bool = True) -> tuple[str, dict]:
    if strip:
        body, tail_frac = strip_tail(mask)
    else:
        body, tail_frac = (mask > 0).astype(np.uint8), 0.0
    f = geometric_features(body)
    if not f:
        return "oval", {}
    f["tail_frac"] = tail_frac
    return classify_features(f), f


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def _read(path: Path) -> np.ndarray:
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Could not read image: {path}")
    return img


def _colors():
    rng = np.random.default_rng(42)
    return {l: tuple(int(c) for c in rng.integers(40, 230, 3)) for l in LABELS}


def annotate(img: np.ndarray, bubbles: list[Bubble], colors: dict) -> np.ndarray:
    out = img.copy()
    for b in bubbles:
        col = colors.get(b.label, (0, 0, 255))
        cs, _ = cv2.findContours(b.mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(out, cs, -1, col, 2, cv2.LINE_AA)
        x, y, w, h = b.bbox
        label = f"{b.label} {b.score:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 2)
        ty = max(th + 6, y - 6)
        cv2.rectangle(out, (x, ty - th - 4), (x + tw + 6, ty + 4), col, -1)
        cv2.putText(out, label, (x + 3, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2, cv2.LINE_AA)
    return out


def run_cli(args):
    seg = Segmenter(model_dir=args.model_dir, device=args.device, pad=args.pad,
                    threshold=args.threshold, min_score=args.min_score)
    colors = _colors()
    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    for p in args.images:
        p = Path(p)
        img = _read(p)
        bubbles = seg.segment(img)
        for b in bubbles:
            b.label, b.features = classify_mask(b.mask)
        vis = annotate(img, bubbles, colors)
        out_path = out_dir / f"{p.stem}_classified{p.suffix or '.png'}"
        cv2.imencode(out_path.suffix, vis)[1].tofile(str(out_path))
        print(f"\n{p.name}: {len(bubbles)} bubble(s) -> {out_path}")
        for i, b in enumerate(bubbles):
            f = b.features
            short = {k: round(float(v), 3) for k, v in f.items() if k in (
                "curv_var", "straight_frac", "extent", "solidity", "roughness",
                "pca", "n_vf", "n_m", "turn_m", "tail_frac")}
            print(f"  [{i}] {b.label:12s} ({LABEL_ZH[b.label]}) score={b.score:.2f} bbox={b.bbox} {short}")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("images", nargs="*", type=Path, help="images to classify")
    ap.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pad", type=int, default=48, help="white border around input (px)")
    ap.add_argument("--threshold", type=float, default=0.5)
    ap.add_argument("--min-score", type=float, default=0.6)
    ap.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "output")
    ap.add_argument("--self-test", action="store_true",
                    help="evaluate on synth_data masks (ground truth)")
    args = ap.parse_args()
    if args.self_test:
        self_test(Path(__file__).resolve().parent / "synth_data")
    else:
        run_cli(args)


def self_test(data_dir: Path):
    """Run the geometry classifier on ground-truth masks; no segmentation."""
    import json

    meta = json.loads((data_dir / "meta.json").read_text(encoding="utf-8"))
    n_ok = 0
    per = {l: [0, 0] for l in LABELS}
    conf = np.zeros((len(LABELS), len(LABELS)), int)
    for m in meta:
        mask = cv2.imread(str(data_dir / f"{m['name']}_mask.png"), cv2.IMREAD_GRAYSCALE)
        pred, f = classify_mask((mask > 127).astype(np.uint8))
        true = m["label"]
        n_ok += pred == true
        per[true][1] += 1
        per[true][0] += pred == true
        conf[LABELS.index(true), LABELS.index(pred)] += 1
    print(f"accuracy: {n_ok}/{len(meta)} = {n_ok / max(len(meta), 1):.3f}")
    for l in LABELS:
        print(f"  {l:8s}: {per[l][0]}/{per[l][1]}")
    print("\nconfusion matrix (rows=true, cols=pred):")
    print("        " + " ".join(f"{l[:6]:>6s}" for l in LABELS))
    for i, l in enumerate(LABELS):
        print(f"{l:8s}" + " ".join(f"{conf[i, j]:6d}" for j in range(len(LABELS))))


if __name__ == "__main__":
    main()
