"""Synthetic conveyor image generator with automatic grade labels.

Every image is rendered from a set of known parameters (grade, defect layout,
lighting, blur). The grade label is taken directly from those parameters, so no
manual annotation is needed.

Dataset design (default 3,450 images):
  * 2,300 "in-condition" images (3 training lighting set-ups), split 70/15/15
    into train / val / test_in.
  * 1,150 "unseen-lighting" images (3 different lighting set-ups) used only for
    testing (test_unseen).

Usage:
    python -m fruitgrade.generate --out data/synthetic --n 3450 --seed 42 \
        --montage docs/sample_grid.png
"""
from __future__ import annotations

import argparse
import csv
from pathlib import Path

import cv2
import numpy as np

IMG_SIZE = 96
GRADES = ["A", "B", "C"]  # A: no defects, B: subtle blemishes, C: heavy defects

IN_CONDITION_LIGHTING = ["neutral", "bright", "soft_gradient"]
UNSEEN_LIGHTING = ["dim", "warm_low", "side_glare"]
BLURS = ["none", "gaussian", "motion"]

# gain: overall brightness; colour: BGR multipliers; gradient: directional
# falloff strength; hotspot: specular glare strength; noise: sensor noise (sigma).
LIGHTING = {
    "neutral":       dict(gain=1.00, colour=(1.00, 1.00, 1.00), gradient=0.00, hotspot=0.0, noise=2.0),
    "bright":        dict(gain=1.30, colour=(1.00, 1.00, 1.00), gradient=0.00, hotspot=0.0, noise=2.0),
    "soft_gradient": dict(gain=1.00, colour=(1.00, 1.00, 1.00), gradient=0.25, hotspot=0.0, noise=2.0),
    "dim":           dict(gain=0.40, colour=(1.00, 1.00, 1.00), gradient=0.00, hotspot=0.0, noise=6.0),
    "warm_low":      dict(gain=0.55, colour=(0.75, 0.95, 1.15), gradient=0.15, hotspot=0.0, noise=5.0),
    "side_glare":    dict(gain=1.00, colour=(1.00, 1.00, 1.00), gradient=0.60, hotspot=0.5, noise=2.0),
}

SPLITS = ("train", "val", "test_in", "test_unseen")


def split_counts(n_total: int) -> tuple[int, int]:
    """Return (n_in_condition, n_unseen_lighting) for a dataset of n_total images."""
    n_in = round(n_total * 2 / 3)
    return n_in, n_total - n_in


# --------------------------------------------------------------------------- #
# Rendering
# --------------------------------------------------------------------------- #
def _belt(rng: np.random.Generator, size: int) -> np.ndarray:
    base = rng.uniform(40, 60)
    img = np.full((size, size, 3), base, np.float32)
    img[..., 0] += 3.0  # slightly blue-grey belt
    x = np.arange(size, dtype=np.float32)
    period = rng.uniform(6, 10)
    ridges = 6.0 * np.sin(2 * np.pi * x / period + rng.uniform(0, 2 * np.pi))
    img += ridges[None, :, None].astype(np.float32)
    noise = rng.normal(0, 6, (size, size)).astype(np.float32)
    img += cv2.GaussianBlur(noise, (0, 0), 1.2)[..., None]
    return img


def _fruit_geometry(rng: np.random.Generator, size: int):
    cx = size / 2 + rng.uniform(-6, 6)
    cy = size / 2 + rng.uniform(-6, 6)
    a = rng.uniform(26, 33)
    b = a * rng.uniform(0.9, 1.0)
    angle = rng.uniform(0, 180)
    return cx, cy, a, b, angle


def _fruit_mask(size: int, geom) -> np.ndarray:
    cx, cy, a, b, angle = geom
    mask = np.zeros((size, size), np.uint8)
    cv2.ellipse(mask, (int(round(cx)), int(round(cy))), (int(round(a)), int(round(b))),
                angle, 0, 360, 255, -1, cv2.LINE_AA)
    return mask


def _defect_spec(rng: np.random.Generator, grade: str):
    """Return (n_spots, radius_range, severity_range, scar_probability)."""
    if grade == "A":
        return 0, (0, 0), (0, 0), 0.0
    if grade == "B":  # subtle: few small, low-contrast blemishes
        return int(rng.integers(1, 3)), (2.0, 3.5), (0.18, 0.35), 0.0
    return int(rng.integers(2, 6)), (4.0, 8.0), (0.50, 0.85), 0.3  # C: heavy


def _fruit_surface(rng: np.random.Generator, size: int, geom, grade: str):
    cx, cy, a, b, _ = geom
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    d = np.sqrt(((xx - cx) / a) ** 2 + ((yy - cy) / b) ** 2)

    # Colour is independent of grade so it cannot be used as a shortcut.
    hue = float(rng.choice([14, 25, 40]) + rng.uniform(-3, 3))  # orange, lemon, lime
    sat = rng.uniform(170, 230)
    val = rng.uniform(190, 235)
    hsv = np.array([[[int(round(hue)), int(round(sat)), int(round(val))]]], np.uint8)
    base = cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)[0, 0].astype(np.float32)

    shade = 1.12 - 0.40 * np.clip(d, 0, 1.3) ** 2 - 0.10 * ((xx - cx) / a + (yy - cy) / b)
    fruit = base[None, None, :] * shade[..., None]

    tex = cv2.GaussianBlur(rng.normal(0, 1, (size, size)).astype(np.float32), (0, 0), 0.8) * 0.07
    fruit *= (1.0 + tex[..., None])

    hx, hy = cx - 0.35 * a, cy - 0.35 * b
    spec = np.exp(-(((xx - hx) / (0.25 * a)) ** 2 + ((yy - hy) / (0.25 * b)) ** 2))
    fruit += 54.0 * spec[..., None]

    # Defects
    n_spots, (r_lo, r_hi), (s_lo, s_hi), scar_p = _defect_spec(rng, grade)
    layer = np.zeros((size, size), np.float32)
    placed = 0
    for _ in range(n_spots):
        sev = float(rng.uniform(s_lo, s_hi))
        rd = float(rng.uniform(r_lo, r_hi))
        ang, rad = rng.uniform(0, 2 * np.pi), rng.uniform(0.0, 0.75)
        px, py = cx + rad * a * np.cos(ang), cy + rad * b * np.sin(ang)
        tmp = np.zeros_like(layer)
        axes = (max(1, int(round(rd * rng.uniform(0.8, 1.3)))),
                max(1, int(round(rd * rng.uniform(0.6, 1.0)))))
        cv2.ellipse(tmp, (int(round(px)), int(round(py))), axes, float(rng.uniform(0, 180)),
                    0, 360, (sev,), -1)
        layer = np.maximum(layer, tmp)
        placed += 1
    if grade == "C" and rng.random() < scar_p:
        tmp = np.zeros_like(layer)
        a0, a1 = rng.uniform(0, 2 * np.pi, 2)
        p0 = (int(cx + 0.6 * a * np.cos(a0)), int(cy + 0.6 * b * np.sin(a0)))
        p1 = (int(cx + 0.6 * a * np.cos(a1)), int(cy + 0.6 * b * np.sin(a1)))
        cv2.line(tmp, p0, p1, (float(rng.uniform(0.4, 0.7)),), 1)
        layer = np.maximum(layer, tmp)
        placed += 1
    layer = cv2.GaussianBlur(layer, (0, 0), 0.7)
    fruit *= (1.0 - layer[..., None] * np.array([0.95, 0.85, 0.70], np.float32))
    return fruit, placed


def apply_lighting(img: np.ndarray, spec: dict, rng: np.random.Generator) -> np.ndarray:
    size = img.shape[0]
    gain = spec["gain"] * rng.uniform(0.92, 1.08)
    colour = np.array(spec["colour"], np.float32) * rng.uniform(0.97, 1.03, 3).astype(np.float32)
    out = img * gain * colour[None, None, :]
    yy, xx = np.mgrid[0:size, 0:size].astype(np.float32)
    if spec["gradient"] > 0:
        ang = rng.uniform(0, 2 * np.pi)
        proj = ((xx - size / 2) * np.cos(ang) + (yy - size / 2) * np.sin(ang)) / (size / 2)
        out *= (1.0 + spec["gradient"] * proj)[..., None]
    if spec["hotspot"] > 0:
        hx, hy = rng.uniform(0.2, 0.8, 2) * size
        blob = np.exp(-(((xx - hx) ** 2 + (yy - hy) ** 2) / (2 * (0.18 * size) ** 2)))
        out += 255.0 * 0.5 * spec["hotspot"] * blob[..., None]
    return out.astype(np.float32)


def apply_blur(img: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    if kind == "gaussian":
        return cv2.GaussianBlur(img, (0, 0), float(rng.uniform(0.8, 1.6)))
    if kind == "motion":  # conveyor motion, roughly horizontal
        k = int(rng.integers(5, 10)) | 1
        kernel = np.zeros((k, k), np.float32)
        kernel[k // 2, :] = 1.0
        rot = cv2.getRotationMatrix2D((k / 2 - 0.5, k / 2 - 0.5), float(rng.uniform(-10, 10)), 1.0)
        kernel = cv2.warpAffine(kernel, rot, (k, k))
        kernel /= max(float(kernel.sum()), 1e-6)
        return cv2.filter2D(img, -1, kernel)
    return img


def render_image(grade: str, lighting: str, blur: str, rng: np.random.Generator,
                 size: int = IMG_SIZE):
    """Render one image. Returns (uint8 BGR image, number of defects placed)."""
    belt = _belt(rng, size)
    geom = _fruit_geometry(rng, size)
    mask = _fruit_mask(size, geom)
    m = cv2.GaussianBlur(mask.astype(np.float32) / 255.0, (0, 0), 0.7)

    shadow = cv2.warpAffine(m, np.float32([[1, 0, 2], [0, 1, 3]]), (size, size))
    shadow = cv2.GaussianBlur(shadow, (0, 0), 2.0)
    belt *= (1.0 - 0.4 * shadow[..., None])

    fruit, n_defects = _fruit_surface(rng, size, geom, grade)
    img = belt * (1.0 - m[..., None]) + fruit * m[..., None]

    img = apply_lighting(img.astype(np.float32), LIGHTING[lighting], rng)
    img = apply_blur(img, blur, rng)
    img = img + rng.normal(0, LIGHTING[lighting]["noise"], img.shape).astype(np.float32)
    return np.clip(img, 0, 255).astype(np.uint8), n_defects


# --------------------------------------------------------------------------- #
# Dataset plan and writing
# --------------------------------------------------------------------------- #
def build_plan(n_total: int, seed: int) -> list[dict]:
    """Decide grade, lighting, blur and split for every image."""
    rng = np.random.default_rng(seed)
    n_in, n_un = split_counts(n_total)

    def make(n: int, lights: list[str]) -> list[dict]:
        grades = np.arange(n) % 3
        rng.shuffle(grades)
        lighting = rng.choice(lights, n)
        blur = rng.choice(BLURS, n, p=[0.4, 0.3, 0.3])
        return [dict(grade=GRADES[g], lighting=str(l), blur=str(b))
                for g, l, b in zip(grades, lighting, blur)]

    in_cond = make(n_in, IN_CONDITION_LIGHTING)
    for grade in GRADES:  # stratified 70/15/15 split
        idx = [i for i, r in enumerate(in_cond) if r["grade"] == grade]
        rng.shuffle(idx)
        n_train, n_val = int(0.70 * len(idx)), int(0.15 * len(idx))
        for j, i in enumerate(idx):
            in_cond[i]["split"] = "train" if j < n_train else "val" if j < n_train + n_val else "test_in"
    unseen = make(n_un, UNSEEN_LIGHTING)
    for r in unseen:
        r["split"] = "test_unseen"
    return in_cond + unseen


def generate_dataset(out_dir, n_total: int = 3450, seed: int = 42) -> list[dict]:
    out = Path(out_dir)
    (out / "images").mkdir(parents=True, exist_ok=True)
    plan = build_plan(n_total, seed)
    for idx, rec in enumerate(plan):
        rng = np.random.default_rng([seed, idx])
        img, n_def = render_image(rec["grade"], rec["lighting"], rec["blur"], rng)
        fname = f"{idx:05d}.png"
        cv2.imwrite(str(out / "images" / fname), img)
        rec.update(filename=f"images/{fname}", label=GRADES.index(rec["grade"]), n_defects=n_def)
    fields = ["filename", "grade", "label", "split", "lighting", "blur", "n_defects"]
    with open(out / "labels.csv", "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows([{k: r[k] for k in fields} for r in plan])
    return plan


def make_montage(path, seed: int = 7, scale: int = 2) -> None:
    """Save a grid: one row per lighting set-up, two examples per grade."""
    lights = IN_CONDITION_LIGHTING + UNSEEN_LIGHTING
    tiles_per_row = 6
    size = IMG_SIZE * scale
    label_w = 170
    canvas = np.full((len(lights) * size, label_w + tiles_per_row * size, 3), 255, np.uint8)
    for r, light in enumerate(lights):
        tag = light + (" (unseen)" if light in UNSEEN_LIGHTING else "")
        cv2.putText(canvas, tag, (6, r * size + size // 2), cv2.FONT_HERSHEY_SIMPLEX,
                    0.5, (0, 0, 0), 1, cv2.LINE_AA)
        for c in range(tiles_per_row):
            grade = GRADES[c // 2]
            rng = np.random.default_rng([seed, r, c])
            img, _ = render_image(grade, light, "none", rng)
            img = cv2.resize(img, (size, size), interpolation=cv2.INTER_NEAREST)
            canvas[r * size:(r + 1) * size, label_w + c * size: label_w + (c + 1) * size] = img
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), canvas)


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", default="data/synthetic")
    p.add_argument("--n", type=int, default=3450)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--montage", default=None, help="optional path for a sample grid image")
    args = p.parse_args()
    plan = generate_dataset(args.out, args.n, args.seed)
    print(f"Wrote {len(plan)} images and labels.csv to {args.out}")
    if args.montage:
        make_montage(args.montage)
        print(f"Wrote sample grid to {args.montage}")


if __name__ == "__main__":
    main()
