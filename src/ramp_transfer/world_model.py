"""2D visual tabletop physics world + DINOv2 latent extraction for Few-Shot World Model tests (v14)."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from PIL import Image, ImageDraw

PUCK_R = 0.08
OBS_POS = (0.52, 0.48)
OBS_R = 0.075
GOAL_POS = (0.82, 0.18)
GOAL_R = 0.10


@dataclass(frozen=True)
class PhysicsRegime:
    name: str
    friction: float
    mass: float
    restitution: float
    tilt_x: float = 0.0
    tilt_y: float = 0.0


SOURCE_REGIMES: list[PhysicsRegime] = [
    PhysicsRegime("wood", friction=0.45, mass=1.0, restitution=0.65),
    PhysicsRegime("ice", friction=0.22, mass=1.0, restitution=0.80),
    PhysicsRegime("rubber", friction=0.75, mass=1.0, restitution=0.45),
    PhysicsRegime("tilted_right", friction=0.45, mass=1.0, restitution=0.65, tilt_x=0.14, tilt_y=0.0),
]

TARGET_REGIMES: list[PhysicsRegime] = [
    PhysicsRegime("heavy_slate", friction=0.55, mass=1.45, restitution=0.55),
    PhysicsRegime("tilted_down", friction=0.35, mass=1.10, restitution=0.70, tilt_x=0.0, tilt_y=0.14),
]

ALL_REGIMES: dict[str, PhysicsRegime] = {r.name: r for r in SOURCE_REGIMES + TARGET_REGIMES}


def _valid_pos(x: float, y: float) -> bool:
    if not (PUCK_R + 0.01 <= x <= 1.0 - PUCK_R - 0.01 and PUCK_R + 0.01 <= y <= 1.0 - PUCK_R - 0.01):
        return False
    dx, dy = x - OBS_POS[0], y - OBS_POS[1]
    return (dx * dx + dy * dy) >= (PUCK_R + OBS_R + 0.015) ** 2


def sample_start(rng: np.random.Generator) -> tuple[float, float]:
    while True:
        x = float(rng.uniform(PUCK_R + 0.02, 1.0 - PUCK_R - 0.02))
        y = float(rng.uniform(PUCK_R + 0.02, 1.0 - PUCK_R - 0.02))
        if _valid_pos(x, y):
            return x, y


def sample_action(rng: np.random.Generator) -> tuple[float, float]:
    angle = float(rng.uniform(0.0, 2.0 * np.pi))
    mag = float(rng.uniform(0.25, 0.95))
    return mag * float(np.cos(angle)), mag * float(np.sin(angle))


def step_physics(
    x: float,
    y: float,
    fx: float,
    fy: float,
    regime: PhysicsRegime,
    n_substeps: int = 30,
    dt: float = 0.035,
) -> tuple[float, float, int]:
    """Apply push impulse (fx, fy) and simulate until rest or fixed horizon; returns (x1, y1, n_bounces)."""
    vx = fx / regime.mass
    vy = fy / regime.mass
    bounces = 0
    ox, oy = OBS_POS
    min_d = PUCK_R + OBS_R

    for _ in range(n_substeps):
        vx += regime.tilt_x * dt
        vy += regime.tilt_y * dt

        speed = float(np.hypot(vx, vy))
        if speed > 1e-6:
            decel = regime.friction * dt
            if decel >= speed:
                vx, vy = 0.0, 0.0
            else:
                scale = (speed - decel) / speed
                vx *= scale
                vy *= scale

        x += vx * dt
        y += vy * dt

        # Wall collisions
        if x < PUCK_R:
            x = PUCK_R
            vx = abs(vx) * regime.restitution
            bounces += 1
        elif x > 1.0 - PUCK_R:
            x = 1.0 - PUCK_R
            vx = -abs(vx) * regime.restitution
            bounces += 1

        if y < PUCK_R:
            y = PUCK_R
            vy = abs(vy) * regime.restitution
            bounces += 1
        elif y > 1.0 - PUCK_R:
            y = 1.0 - PUCK_R
            vy = -abs(vy) * regime.restitution
            bounces += 1

        # Central circular bumper collision
        dx, dy = x - ox, y - oy
        dist = float(np.hypot(dx, dy))
        if dist < min_d and dist > 1e-9:
            nx, ny = dx / dist, dy / dist
            x = ox + nx * min_d
            y = oy + ny * min_d
            vn = vx * nx + vy * ny
            if vn < 0:
                vx -= (1.0 + regime.restitution) * vn * nx
                vy -= (1.0 + regime.restitution) * vn * ny
                bounces += 1

    return float(x), float(y), bounces


def render_frame(x: float, y: float, size: int = 224) -> Image.Image:
    """Render a clean 2D tabletop scene with grid, central bumper, goal ring, and shaded puck."""
    img = Image.new("RGB", (size, size), (236, 233, 226))
    draw = ImageDraw.Draw(img)

    # Subtle tabletop border & grid
    pad = int(0.02 * size)
    draw.rectangle([pad, pad, size - pad, size - pad], outline=(195, 190, 180), width=2)
    for k in range(1, 5):
        g = int(k * size / 5)
        draw.line([(g, pad), (g, size - pad)], fill=(224, 220, 212), width=1)
        draw.line([(pad, g), (size - pad, g)], fill=(224, 220, 212), width=1)

    # Goal zone (soft emerald ring)
    gx, gy, gr = int(GOAL_POS[0] * size), int(GOAL_POS[1] * size), int(GOAL_R * size)
    draw.ellipse([gx - gr, gy - gr, gx + gr, gy + gr], fill=(212, 236, 222), outline=(66, 153, 108), width=3)

    # Central bumper obstacle with drop shadow
    ox, oy, obr = int(OBS_POS[0] * size), int(OBS_POS[1] * size), int(OBS_R * size)
    sh = max(2, size // 56)
    draw.ellipse([ox - obr + sh, oy - obr + sh, ox + obr + sh, oy + obr + sh], fill=(185, 180, 172))
    draw.ellipse([ox - obr, oy - obr, ox + obr, oy + obr], fill=(78, 84, 96), outline=(45, 50, 58), width=2)
    draw.ellipse(
        [ox - obr // 2, oy - obr // 2, ox - obr // 8, oy - obr // 8],
        fill=(132, 140, 156),
    )

    # Puck with drop shadow and specular highlight
    px, py, pr = int(x * size), int(y * size), int(PUCK_R * size)
    draw.ellipse([px - pr + sh, py - pr + sh, px + pr + sh, py + pr + sh], fill=(175, 170, 162))
    draw.ellipse([px - pr, py - pr, px + pr, py + pr], fill=(218, 82, 56), outline=(140, 42, 26), width=2)
    draw.ellipse([px - pr // 2, py - pr // 2, px - pr // 6, py - pr // 6], fill=(248, 156, 136))

    return img


def generate_episodes(
    regime: PhysicsRegime,
    n_episodes: int,
    steps_per_ep: int,
    seed: int,
) -> list[dict]:
    """Generate independent episodes; each transition records (ep, step, x0, y0, fx, fy, x1, y1, bounces)."""
    rng = np.random.default_rng(seed)
    rows: list[dict] = []
    for ep in range(n_episodes):
        x, y = sample_start(rng)
        for step in range(steps_per_ep):
            fx, fy = sample_action(rng)
            x1, y1, bounces = step_physics(x, y, fx, fy, regime)
            rows.append(
                {
                    "regime": regime.name,
                    "ep": ep,
                    "step": step,
                    "x0": x,
                    "y0": y,
                    "fx": fx,
                    "fy": fy,
                    "x1": x1,
                    "y1": y1,
                    "bounces": bounces,
                }
            )
            x, y = x1, y1
    return rows


def embed_images_dinov2(
    images: list[Image.Image],
    model_name: str = "facebook/dinov2-small",
    batch_size: int = 32,
    return_patches: bool = False,
) -> dict[str, np.ndarray]:
    """Extract frozen DINOv2 global (CLS+mean) and spatial (2x2 quadrant pooled patches) features."""
    import torch
    from transformers import AutoImageProcessor, AutoModel

    proc = AutoImageProcessor.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name).eval()
    torch.set_num_threads(8)

    glob_list, spat_list, patch_list = [], [], []
    with torch.no_grad():
        for s in range(0, len(images), batch_size):
            ims = images[s : s + batch_size]
            h = model(**proc(images=ims, return_tensors="pt")).last_hidden_state  # (B, 1 + 256, 384)
            cls = h[:, 0]
            patches = h[:, 1:]  # (B, 256, 384)
            g = int(round(patches.shape[1] ** 0.5))
            grid = patches.reshape(len(ims), g, g, -1)  # (B, 16, 16, 384)

            # Global: CLS + mean patch
            glob = torch.cat([cls, patches.mean(dim=1)], dim=1).numpy().astype(np.float32)
            glob_list.append(glob)

            # Spatial 2x2 quadrant pooling: preserves object location in the frame
            half = g // 2
            q00 = grid[:, :half, :half].mean(dim=(1, 2))
            q01 = grid[:, :half, half:].mean(dim=(1, 2))
            q10 = grid[:, half:, :half].mean(dim=(1, 2))
            q11 = grid[:, half:, half:].mean(dim=(1, 2))
            spat = torch.cat([q00, q01, q10, q11], dim=1).numpy().astype(np.float32)
            spat_list.append(spat)

            if return_patches:
                patch_list.append(grid.numpy().astype(np.float32))

    out = {
        "global": np.concatenate(glob_list, axis=0),
        "spatial": np.concatenate(spat_list, axis=0),
    }
    if return_patches:
        out["patches"] = np.concatenate(patch_list, axis=0)
    return out
