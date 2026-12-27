"""Seeded synthetic defects, only to compare models without real defect pictures (a proxy, see SPEC.md 6.3.4)."""

import numpy as np

KINDS = ("recolour", "erase", "shift")


def synth_defect(image: np.ndarray, kind: str, rng: np.random.Generator) -> np.ndarray:
    """Returns a copy of the BGR picture with one rectangle changed. The side is 3-12 % of the picture."""
    out = image.copy()
    h, w = image.shape[:2]
    rh, rw = (int(rng.uniform(0.03, 0.12) * s) + 1 for s in (h, w))
    y, x = int(rng.integers(0, h - rh)), int(rng.integers(0, w - rw))
    area = out[y:y + rh, x:x + rw]
    if kind == "recolour":
        area[:] = area * 0.5 + rng.integers(0, 256, 3) * 0.5  # tint with a random colour
    elif kind == "erase":
        area[:] = image[y:y + rh, x:x + rw].mean(axis=(0, 1))  # flat patch, like a missing brick
    elif kind == "shift":
        dy, dx = (int(rng.integers(3, 9)) * int(rng.choice([-1, 1])) for _ in range(2))
        area[:] = np.roll(image, (dy, dx), axis=(0, 1))[y:y + rh, x:x + rw]
    else:
        raise ValueError(f"unknown defect kind: {kind}")
    return out
