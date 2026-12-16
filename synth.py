"""Synthetic comic speech-bubble generator for testing the balloon classifier.

Each sample is a page-like RGB image plus a ground-truth binary mask of the
balloon body (tail included, as the segmentation model outputs it).
Shapes are analytic and controllable so we know the true type.

Usage:
    python synth.py --out synth_data --per-class 12
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# Balloon classes we generate. Names line up with classify.py's labels.
CLASSES = [
    "oval",        # 椭圆/圆形对话气泡
    "rect",        # 矩形/方形旁白框
    "wiggled",     # 不规则手绘/波浪边缘
    "cloud",       # 云朵/思考气泡（边缘由多个圆弧组成）
    "burst",       # 锯齿/爆炸形（喊叫）
    "spiky",       # 放射状/刺猬形（震惊、内心呐喊）
    "polygon",     # 棱角/多边形（机器人、电子音）
    "tall",        # 细长椭圆（竖排日漫）
    "rounded_rect",  # 圆角矩形（日漫竖排气泡）
]


@dataclass
class Sample:
    image: np.ndarray  # BGR
    mask: np.ndarray   # uint8 0/1, balloon body only
    label: str


# ---------- shape builders (return polygon points in image coords) ----------

def _ellipse_points(cx, cy, rx, ry, n=360, angle=0.0):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    x = rx * np.cos(t)
    y = ry * np.sin(t)
    ca, sa = math.cos(angle), math.sin(angle)
    return np.stack([cx + x * ca - y * sa, cy + x * sa + y * ca], axis=1)


def _rect_points(cx, cy, w, h, angle=0.0, r=0.0):
    """Rectangle, optionally with rounded corners of radius r."""
    if r <= 0:
        pts = np.array([[-w/2, -h/2], [w/2, -h/2], [w/2, h/2], [-w/2, h/2]])
    else:
        r = min(r, w / 2 - 1, h / 2 - 1)
        pts = []
        for (sx, sy, a0) in [(1, -1, -90), (1, 1, 0), (-1, 1, 90), (-1, -1, 180)]:
            ox, oy = sx * (w/2 - r), sy * (h/2 - r)
            for k in range(8):
                a = math.radians(a0 + 90 * k / 7)
                pts.append([ox + r * math.cos(a), oy + r * math.sin(a)])
        pts = np.array(pts)
    ca, sa = math.cos(angle), math.sin(angle)
    return np.stack([cx + pts[:, 0] * ca - pts[:, 1] * sa,
                     cy + pts[:, 0] * sa + pts[:, 1] * ca], axis=1)


def _wobble(points, amp, freq, phase=0.0, center=None):
    """Displace points along their normal by a sum of smooth sines."""
    c = np.asarray(center if center is not None else points.mean(0), float)
    rad = points - c
    ln = np.linalg.norm(rad, axis=1, keepdims=True)
    ln[ln == 0] = 1
    nrm = rad / ln
    ang = np.arctan2(rad[:, 1], rad[:, 0])
    d = (np.sin(ang * freq + phase) * amp * 0.6 +
         np.sin(ang * freq * 2.3 + phase * 1.7) * amp * 0.3 +
         np.sin(ang * freq * 0.5 + phase * 0.4) * amp * 0.5)
    return points + nrm * d[:, None]


def _cloud_points(cx, cy, rx, ry, bumps=9, depth=0.28, seed=0):
    """Scalloped cloud: base ellipse + sinusoidal bumps (arcs)."""
    rng = np.random.default_rng(seed)
    n = 720
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    # variable bump lengths make it look hand-drawn
    t_shift = t + 0.35 * np.sin(t * (bumps * 0.5 + rng.random()) + rng.random() * 6.28)
    bump = np.abs(np.sin(t_shift * bumps / 2.0)) ** 0.55  # rounded lobes
    scale = 1.0 - depth * (1.0 - bump) + 0.05 * np.sin(t * 3 + rng.random() * 6)
    x = rx * scale * np.cos(t)
    y = ry * scale * np.sin(t)
    return np.stack([cx + x, cy + y], axis=1)


def _burst_points(cx, cy, rx, ry, spikes=18, spike_len=0.35, seed=0):
    """Jagged burst: star polygon with alternating outer/inner vertices."""
    rng = np.random.default_rng(seed)
    n = spikes * 2
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    radii = np.ones(n)
    radii[1::2] = 1.0 - spike_len * (0.6 + 0.4 * rng.random(spikes + (n % 2)))
    jitter = 0.08 * (rng.random(n) - 0.5)
    radii = radii + jitter
    pts = np.stack([rx * radii * np.cos(t), ry * radii * np.sin(t)], axis=1)
    # slight rotation jitter on spike positions
    t2 = t + 0.05 * np.sin(t * 3 + rng.random() * 6)
    pts = np.stack([rx * radii * np.cos(t2), ry * radii * np.sin(t2)], axis=1)
    return np.stack([cx + pts[:, 0], cy + pts[:, 1]], axis=1)


def _spiky_points(cx, cy, rx, ry, spikes=36, spike_len=0.22, seed=0):
    """Denser, finer spikes (shout/anger burst 'starburst')."""
    return _burst_points(cx, cy, rx, ry, spikes=spikes, spike_len=spike_len, seed=seed)


def _polygon_points(cx, cy, rx, ry, sides=7, angle=0.0, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, sides, endpoint=False) + angle
    r = 1.0 + 0.12 * (rng.random(sides) - 0.5)
    pts = np.stack([rx * r * np.cos(t), ry * r * np.sin(t)], axis=1)
    return np.stack([cx + pts[:, 0], cy + pts[:, 1]], axis=1)


TAIL_KINDS = ["none", "short", "long", "curved"]


def _draw_tail(mask, body_pts, rng, kind):
    """Add a speech-balloon tail to the mask by drawing a tapered triangle
    that overlaps the body so the two shapes form one connected region."""
    if kind == "none":
        return
    c = body_pts.mean(0)
    diag = float(np.linalg.norm(body_pts.max(0) - body_pts.min(0)))
    # Anchor on a body boundary point whose outward direction is mostly down
    # (tails usually point at the speaker below the balloon).
    v_all = body_pts - c
    v_norm = np.linalg.norm(v_all, axis=1) + 1e-6
    v_all = v_all / v_norm[:, None]
    down = v_all[:, 1] > 0.25
    cand = np.where(down)[0]
    if len(cand) == 0:
        cand = np.arange(len(body_pts))
    idx = int(rng.choice(cand))
    p = body_pts[idx]
    v = v_all[idx]
    if kind == "short":
        length = rng.uniform(0.22, 0.4) * diag / 2
    elif kind == "long":
        length = rng.uniform(0.5, 0.95) * diag / 2
    else:
        length = rng.uniform(0.35, 0.65) * diag / 2
    half_w = rng.uniform(0.06, 0.12) * diag / 2
    tang = np.array([-v[1], v[0]])
    bend = rng.uniform(-0.6, 0.6) if kind == "curved" else 0.0
    tip = p + v * length + tang * bend * length
    if kind == "short":
        # bulb type: small circle attached to the body
        rad = max(4.0, length * 0.55)
        cc = p + v * (length - rad)
        sc = _ellipse_points(cc[0], cc[1], rad, rad, n=60)
    else:
        # tapered triangle; base slightly inside the body to guarantee overlap
        base_l = p - v * (half_w * 0.6) + tang * half_w
        base_r = p - v * (half_w * 0.6) - tang * half_w
        mid = p + tang * half_w * 0.35 + v * length * 0.5
        mid2 = p - tang * half_w * 0.35 + v * length * 0.5
        sc = np.array([base_l, mid, tip, mid2, base_r])
    cv2.fillPoly(mask, [np.round(sc).astype(np.int32)], 1)


def _make_shape(cls, cx, cy, rx, ry, rng) -> np.ndarray:
    if cls == "oval":
        return _ellipse_points(cx, cy, rx, ry, n=360, angle=rng.uniform(-0.3, 0.3))
    if cls == "tall":
        return _ellipse_points(cx, cy, rx * rng.uniform(0.75, 1.25), ry * rng.uniform(1.6, 2.4), n=360,
                               angle=rng.uniform(-0.15, 0.15))
    if cls == "rect":
        return _rect_points(cx, cy, rx * 2, ry * 2, angle=rng.uniform(-0.08, 0.08),
                            r=rng.uniform(0, 0.1) * min(rx, ry))
    if cls == "rounded_rect":
        # japanese-manga vertical bubble: box with large corner radius
        hgt = rng.uniform(1.25, 1.7)
        return _rect_points(cx, cy, rx * 2, ry * 2 * hgt, angle=rng.uniform(-0.08, 0.08),
                            r=rng.uniform(0.3, 0.55) * min(rx, ry))
    if cls == "wiggled":
        base = _ellipse_points(cx, cy, rx, ry, n=360, angle=rng.uniform(-0.3, 0.3))
        return _wobble(base, amp=rng.uniform(0.06, 0.14) * min(rx, ry), freq=rng.uniform(4, 9),
                       phase=rng.uniform(0, 6.28), center=(cx, cy))
    if cls == "cloud":
        # few large rounded bumps (thought balloon)
        return _cloud_points(cx, cy, rx, ry, bumps=int(rng.integers(7, 11)),
                             depth=rng.uniform(0.2, 0.32), seed=int(rng.integers(1 << 30)))
    if cls == "burst":
        # sharp triangular spikes, tall teeth
        return _burst_points(cx, cy, rx, ry, spikes=int(rng.integers(11, 18)),
                             spike_len=rng.uniform(0.3, 0.45), seed=int(rng.integers(1 << 30)))
    if cls == "spiky":
        # many dense shallow teeth (gearshape / anger)
        return _spiky_points(cx, cy, rx, ry, spikes=int(rng.integers(36, 52)),
                             spike_len=rng.uniform(0.1, 0.18), seed=int(rng.integers(1 << 30)))
    if cls == "polygon":
        return _polygon_points(cx, cy, rx, ry, sides=int(rng.integers(5, 8)),
                               angle=rng.uniform(0, 6.28), seed=int(rng.integers(1 << 30)))
    raise ValueError(cls)


def _background(h, w, rng) -> np.ndarray:
    """Manga-like page background: white with panels / screentone / hatching."""
    img = np.full((h, w, 3), 255, np.uint8)
    mode = rng.integers(0, 4)
    if mode == 0:
        return img
    if mode == 1:
        # grey panel band
        y0 = int(rng.uniform(0.15, 0.75) * h)
        img[y0:, :] = int(rng.uniform(110, 170))
        # horizontal line
        img[max(0, y0 - 2):y0 + 2, :] = 20
    elif mode == 2:
        # hatching / screentone gradient
        g = np.tile(np.linspace(180, 245, w)[None, :], (h, 1))
        img[..., 0] = g; img[..., 1] = g; img[..., 2] = g
        if rng.random() < 0.5:
            img = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    else:
        # noise / paper texture
        noise = rng.integers(0, 25, (h, w, 1))
        img = np.clip(255 - noise, 0, 255).astype(np.uint8).repeat(3, axis=2)
    return img


def _inscribed_text(img, mask, rng):
    """Draw fake text strokes inside the balloon's largest inscribed region so
    the interior isn't a flat white block.  The distance transform keeps text
    away from the outline and tail neck."""
    ys, xs = np.where(mask > 0)
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    cw, ch = x1 - x0, y1 - y0
    if cw < 50 or ch < 50:
        return
    # shrink mask so text sits inside the body, ignoring thin tails
    dist = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    inner = (dist > max(4.0, 0.08 * min(cw, ch))).astype(np.uint8)
    iy, ix = np.where(inner > 0)
    if len(ix) == 0:
        return
    ix0, ix1, iy0, iy1 = ix.min(), ix.max(), iy.min(), iy.max()
    icw, ich = ix1 - ix0, iy1 - iy0
    lines = int(rng.integers(2, 5))
    lh = ich / (lines + 1.5)
    if lh < 10:
        return
    for i in range(lines):
        ly = int(iy0 + ich * 0.5 + (i - (lines - 1) / 2) * lh)
        lw = int(icw * rng.uniform(0.45, 0.85))
        lx = int(ix0 + (icw - lw) / 2)
        cv2.putText(img, "".join(rng.choice(list("ABCDEFGHIJKLMNOPQRSTUVWXYZ"), int(rng.integers(3, 8)))),
                    (lx, ly), rng.choice([cv2.FONT_HERSHEY_SIMPLEX, cv2.FONT_HERSHEY_DUPLEX]),
                    max(0.35, lh / 48), (int(rng.integers(0, 60)),) * 3, max(1, int(lh / 20)), cv2.LINE_AA)


def make_sample(cls, rng, size=None) -> Sample:
    """Generate one sample; retries until the balloon does not touch the border
    (clipped shapes would confuse the shape classifier)."""
    for attempt in range(8):
        s = _make_sample_once(cls, rng, size, shrink=1.0 - 0.07 * attempt)
        m = s.mask
        if not (m[0].any() or m[-1].any() or m[:, 0].any() or m[:, -1].any()):
            return s
    return s


def _make_sample_once(cls, rng, size=None, shrink=1.0) -> Sample:
    if size is None:
        size = int(rng.integers(240, 520))
    h = w = size
    img = _background(h, w, rng)
    # centre + size of the balloon
    cx = rng.uniform(0.45, 0.55) * w
    cy = rng.uniform(0.42, 0.55) * h
    if cls in ("tall", "rect", "rounded_rect"):
        rx = rng.uniform(0.16, 0.26) * w * shrink
        ry = rng.uniform(0.18, 0.28) * h * shrink
    else:
        rx = rng.uniform(0.22, 0.32) * w * shrink
        ry = rng.uniform(0.22, 0.32) * h * shrink
    pts = _make_shape(cls, cx, cy, rx, ry, rng)
    mask = np.zeros((h, w), np.uint8)
    cv2.fillPoly(mask, [np.round(pts).astype(np.int32)], 1)

    # tail for speech-like shapes (not rect / polygon / spiky)
    kind = "none"
    if cls in ("oval", "tall", "wiggled", "cloud", "rounded_rect"):
        kind = TAIL_KINDS[int(rng.integers(0, len(TAIL_KINDS)))]
    elif cls in ("burst", "spiky", "polygon"):
        if rng.random() < 0.4:
            kind = "short"
    _draw_tail(mask, pts, rng, kind)

    # soft mask edge (the segmentation model outputs soft edges)
    mask_f = cv2.GaussianBlur(mask.astype(np.float32), (0, 0), 1.0)
    mask = (mask_f >= 0.5).astype(np.uint8)

    # white interior, black outline
    img[mask > 0] = (255, 255, 255)
    cs, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    thick = int(rng.integers(2, 5)) if size < 380 else int(rng.integers(2, 6))
    cv2.drawContours(img, cs, -1, (int(rng.integers(0, 40)),) * 3, thick, cv2.LINE_AA)
    _inscribed_text(img, mask, rng)
    return Sample(img, mask, cls)


def generate(out_dir: Path, per_class: int, seed: int = 0):
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(seed)
    meta = []
    for cls in CLASSES:
        for i in range(per_class):
            s = make_sample(cls, rng)
            name = f"{cls}_{i:02d}"
            cv2.imwrite(str(out_dir / f"{name}.png"), s.image)
            cv2.imwrite(str(out_dir / f"{name}_mask.png"), s.mask * 255)
            meta.append({"name": name, "label": cls})
    with open(out_dir / "meta.json", "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=1)
    print(f"Wrote {len(meta)} samples to {out_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", type=Path, default=Path("synth_data"))
    p.add_argument("--per-class", type=int, default=12)
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    generate(a.out, a.per_class, a.seed)


if __name__ == "__main__":
    main()
