"""Living room at night with a staircase up to a dark landing (for "don't answer" horror).

Couch facing a TV, floor lamp, front door, window with moonlight, family photos and a staircase along
the back wall that leads up through an opening in the ceiling to a pitch-dark landing.
"""

from __future__ import annotations

import numpy as np

from .mesh import MeshBuilder, hex_color, scale, translate

ROOM = np.array([-1500.0, 0.0, 0.0])
HX, HZ, H = 5.0, 4.0, 3.0
SXZ, SY = 1.4, 1.2  # the room is built in these local units and scaled up (a big, tall family room)
SCALE = np.array([SXZ, SY, SXZ])

COUCH_LOCAL = np.array([0.6, 0.0, 1.6])
SEAT = 0.5
TV_LOCAL = np.array([-HX + 0.25, 1.35, 1.6])
LAMP_LOCAL = np.array([2.4, 1.75, 2.9])
DOOR_HINGE_LOCAL = np.array([-3.6, 0.0, HZ - 0.1])  # front door in the +z wall, panel along +x
DOOR_W, DOOR_H = 1.2, 2.2
LANDING_LOCAL = np.array([-0.4, 2.0, -3.3])  # halfway up the stairs, in the half-dark
STAIR_FOOT_LOCAL = np.array([-2.6, 0.0, -2.0])

BOUNDS_MIN = ROOM + np.array([-HX + 0.35, 0.35, -HZ + 0.4]) * SCALE
BOUNDS_MAX = ROOM + np.array([HX - 0.35, H - 0.2, HZ - 0.35]) * SCALE

WALL = hex_color("#5b5470")
WALL2 = hex_color("#4c465f")
FLOOR = hex_color("#8a6446")
WOOD = hex_color("#6b4a30")
DARK = hex_color("#0d0c12")
WINDOW = hex_color("#2c3e78")


def world(local) -> np.ndarray:
    return ROOM + np.asarray(local, dtype=np.float64) * SCALE


def seat_height() -> float:
    """World height of the couch seat top (figures sit on it unscaled)."""
    return SEAT * SY


def build_static() -> np.ndarray:
    mb = MeshBuilder()
    with mb.transform(translate(*ROOM) @ scale(SXZ, SY, SXZ)):
        t = 0.2
        mb.box_min((-HX - t, -0.2, -HZ - t), (HX + t, 0.0, HZ + t), FLOOR)
        for z in np.arange(-HZ, HZ, 0.55):
            mb.box_min((-HX, 0.0, z), (HX, 0.012, z + 0.03), hex_color("#73523a"))
        # ceiling with a big opening: a dark gallery (upstairs) above the back of the room
        mb.box_min((-HX - t, H, -0.5), (HX + t, H + t, HZ + t), hex_color("#4a4458"))
        mb.box_min((-HX - t, H, -HZ - t), (-0.6, H + t, -0.5), hex_color("#4a4458"))
        # walls
        mb.box_min((-HX - t, 0, -HZ - t), (HX + t, H, -HZ), WALL2)  # back wall (stairs side)
        mb.box_min((-HX - t, 0, -HZ), (-HX, H, HZ), WALL)  # TV wall
        mb.box_min((-HX, 0, HZ), (-3.6, H, HZ + t), WALL)  # front wall left of door
        mb.box_min((-2.4, 0, HZ), (HX + t, H, HZ + t), WALL)
        mb.box_min((-3.6, DOOR_H, HZ), (-2.4, H, HZ + t), WALL)
        mb.box_min((-3.7, 0, HZ - 0.06), (-3.6, DOOR_H + 0.1, HZ), hex_color("#e8e2d0"))  # door frame
        mb.box_min((-2.4, 0, HZ - 0.06), (-2.3, DOOR_H + 0.1, HZ), hex_color("#e8e2d0"))
        mb.box_min((-3.7, DOOR_H, HZ - 0.06), (-2.3, DOOR_H + 0.1, HZ), hex_color("#e8e2d0"))
        # +x wall with window
        mb.box_min((HX, 0, -HZ), (HX + t, 1.0, HZ), WALL)
        mb.box_min((HX, 2.3, -HZ), (HX + t, H, HZ), WALL)
        mb.box_min((HX, 1.0, -HZ), (HX + t, 2.3, 0.2), WALL)
        mb.box_min((HX, 1.0, 1.8), (HX + t, 2.3, HZ), WALL)
        mb.box_min((HX - 0.02, 1.62, 0.2), (HX + t, 1.68, 1.8), hex_color("#e8e2d0"))
        mb.box_min((HX - 0.02, 1.0, 0.97), (HX + t, 2.3, 1.03), hex_color("#e8e2d0"))
        # upstairs gallery: dark, with a railing you can see from the couch
        mb.box_min((1.0, H - 0.1, -HZ), (HX, H + 0.05, -0.5), hex_color("#2a2430"))  # gallery floor
        mb.box_min((-0.6, H, -HZ - t), (HX + t, H + 3.0, -HZ), DARK)
        mb.box_min((HX, H, -HZ), (HX + t, H + 3.0, -0.5), DARK)
        mb.box_min((-0.8, H, -HZ - t), (-0.6, H + 3.0, -0.5), DARK)
        mb.box_min((-0.8, H + 3.0, -HZ - t), (HX + t, H + 3.2, -0.5), DARK)
        mb.box_min((-0.8, H + 1.6, -0.6), (HX + t, H + 3.0, -0.5), DARK)  # wall above the gallery opening
        for x in np.arange(1.1, HX, 0.45):  # gallery railing
            mb.box((x, H + 0.5, -0.55), (0.06, 1.0, 0.06), hex_color("#e8e2d0"))
        mb.box((3.0, H + 1.0, -0.55), (4.0, 0.08, 0.08), hex_color("#e8e2d0"))
        mb.box_min((3.4, H, -HZ + 0.02), (4.4, H + 2.2, -HZ + 0.06), hex_color("#1a1620"))  # upstairs doorway
        # staircase along the back wall going up towards +x
        steps = 9
        for k in range(steps):
            x0 = -2.6 + k * (3.6 / steps)
            y1 = (k + 1) * H / steps
            mb.box_min((x0, 0.0, -HZ), (x0 + 3.6 / steps + 0.02, y1, -2.6), WOOD)
            mb.box_min((x0, y1, -HZ), (x0 + 0.06, y1 + 0.02, -2.6), hex_color("#e8e2d0"))
        mb.box_min((1.0, 0.0, -HZ), (HX, H - 0.1, -2.6), hex_color("#3e3650"))  # under the top of the stairs
        for k in range(7):  # banister
            x = -2.4 + k * 0.6
            y = (x + 2.6) / 3.6 * H
            mb.box((x, y + 0.5, -2.6), (0.06, 1.0, 0.06), hex_color("#e8e2d0"))
        mb.box((-0.8, 1.9, -2.6), (4.2, 0.08, 0.08), hex_color("#e8e2d0"))
        # furniture
        cx, _, cz = COUCH_LOCAL
        mb.box((cx, 0.25, cz), (1.0, 0.5, 2.6), hex_color("#3d6a8a"))  # seat (facing -x)
        mb.box((cx + 0.45, 0.75, cz), (0.3, 1.0, 2.6), hex_color("#335a76"))  # back
        for s in (-1, 1):
            mb.box((cx, 0.55, cz + s * 1.35), (1.0, 0.6, 0.25), hex_color("#335a76"))
        mb.box((cx - 0.05, 0.52, cz - 0.6), (0.7, 0.1, 0.6), hex_color("#ff9fb5"))  # blanket
        mb.box((-1.6, 0.25, cz), (1.0, 0.5, 1.4), WOOD)  # coffee table
        mb.box((-HX + 0.3, 0.4, cz), (0.6, 0.8, 2.4), WOOD)  # TV stand
        mb.box((-HX + 0.2, 1.35, cz), (0.12, 1.1, 1.9), hex_color("#141418"))  # TV frame
        mb.box((LAMP_LOCAL[0], 0.85, LAMP_LOCAL[2]), (0.08, 1.7, 0.08), hex_color("#2a2a2a"))
        mb.box((LAMP_LOCAL[0], 0.03, LAMP_LOCAL[2]), (0.5, 0.06, 0.5), hex_color("#2a2a2a"))
        mb.box_min((-2.4, 0.01, 0.4), (2.0, 0.025, 2.9), hex_color("#8a3b4a"))  # rug
        for x, c in ((-0.5, "#ffd23f"), (1.0, "#3d9bff"), (2.5, "#3ddc97")):  # family photos
            mb.box((x, 1.9, -HZ + 0.05), (0.7, 0.55, 0.05), hex_color("#e8e2d0"))
            mb.box((x, 1.9, -HZ + 0.08), (0.55, 0.4, 0.03), hex_color(c))
        mb.box((3.6, 0.9, 3.6), (1.2, 1.8, 0.5), WOOD)  # cupboard
        mb.box((3.6, 1.83, 3.6), (0.18, 0.06, 0.12), hex_color("#e8d27a"))
        _details(mb)
    return mb.build()


def _details(mb: MeshBuilder) -> None:
    """Baseboards, wainscoting, bookshelf, curtains, plants, clock, coat rack, ceiling lamp, kitchen pass."""
    trim = hex_color("#e8e2d0")
    panel = hex_color("#4f4864")
    # baseboards and a wainscot rail on every wall
    mb.box_min((-HX, 0.0, -HZ), (HX, 0.12, -HZ + 0.03), trim)
    mb.box_min((-HX, 0.0, -HZ), (-HX + 0.03, 0.12, HZ), trim)
    mb.box_min((-HX, 0.0, HZ - 0.03), (-3.7, 0.12, HZ), trim)
    mb.box_min((-2.3, 0.0, HZ - 0.03), (HX, 0.12, HZ), trim)
    mb.box_min((HX - 0.03, 0.0, -HZ), (HX, 0.12, HZ), trim)
    mb.box_min((-HX, 0.9, -HZ), (-HX + 0.04, 0.95, HZ), trim)
    mb.box_min((-2.3, 0.9, HZ - 0.04), (HX, 0.95, HZ), trim)
    for z in np.arange(-HZ + 0.4, HZ - 0.3, 0.9):  # wainscot panels on the TV wall
        if 0.2 < z < 3.0:
            continue
        mb.box_min((-HX, 0.2, z), (-HX + 0.025, 0.8, z + 0.65), panel)
    # bookshelf on the window wall
    mb.box_min((HX - 0.45, 0.0, -2.3), (HX - 0.02, 2.3, -0.5), hex_color("#4a3222"))
    book_cols = ["#c0392b", "#2e86c1", "#f1c40f", "#27ae60", "#8e44ad", "#e67e22", "#ecf0f1"]
    for k, y in enumerate((0.35, 0.85, 1.35, 1.85)):
        mb.box_min((HX - 0.44, y - 0.05, -2.28), (HX - 0.03, y, -0.52), hex_color("#5a3e2a"))
        z = -2.25
        i = k
        while z < -0.6:
            w = 0.08 + 0.05 * ((i * 7) % 3)
            hgt = 0.3 + 0.05 * ((i * 5) % 3)
            mb.box_min((HX - 0.38, y, z), (HX - 0.1, y + hgt, z + w), hex_color(book_cols[i % len(book_cols)]))
            z += w + 0.015
            i += 1
    # curtains beside the window
    for z0, z1 in ((-0.15, 0.25), (1.75, 2.15)):
        mb.box_min((HX - 0.12, 0.6, z0), (HX - 0.04, 2.7, z1), hex_color("#7a2638"))
    mb.box_min((HX - 0.1, 2.72, -0.3), (HX - 0.05, 2.78, 2.3), hex_color("#2a2a2a"))
    # potted plants
    for x, z in ((4.4, 2.6),):
        mb.cylinder((x, 0.25, z), 0.28, 0.5, hex_color("#c46a3a"), segments=8)
        mb.icosphere((x, 0.85, z), 0.45, hex_color("#3f8a4a"), squash=(1.0, 1.2, 1.0))
        mb.icosphere((x + 0.15, 1.2, z - 0.1), 0.3, hex_color("#4fa35a"))
    # wall clock above the TV (stopped at 2:00)
    mb.cylinder((-HX + 0.04, 2.45, 1.6), 0.3, 0.05, trim, segments=12, axis="x")
    mb.box((-HX + 0.08, 2.55, 1.6), (0.02, 0.2, 0.04), hex_color("#1a1a1a"))
    mb.box((-HX + 0.08, 2.45, 1.68), (0.02, 0.04, 0.16), hex_color("#1a1a1a"))
    # coat rack and shoes by the front door
    mb.box((-4.4, 0.9, 3.7), (0.08, 1.8, 0.08), hex_color("#3a2a20"))
    mb.box((-4.4, 1.75, 3.7), (0.5, 0.06, 0.06), hex_color("#3a2a20"))
    mb.box((-4.25, 1.35, 3.68), (0.35, 0.7, 0.25), hex_color("#2f5a8a"))  # mom's coat
    for x in (-4.6, -4.25):
        mb.box((x, 0.06, 3.5), (0.2, 0.12, 0.38), hex_color("#2a2a33"))
    # ceiling lamp (off) and a smoke detector with a red dot
    mb.box((1.5, H - 0.25, 2.0), (0.04, 0.5, 0.04), hex_color("#2a2a2a"))
    mb.cone((1.5, H - 0.6, 2.0), 0.4, 0.3, hex_color("#3a3a44"), segments=8)
    mb.cylinder((-2.0, H - 0.03, 2.4), 0.12, 0.05, trim, segments=8)
    mb.box((-2.0, H - 0.06, 2.48), (0.03, 0.02, 0.03), hex_color("#ff2020"))
    # pass-through to a dark kitchen on the TV wall side of the front wall
    mb.box_min((0.8, 1.0, HZ - 0.04), (2.4, 2.1, HZ), hex_color("#12101a"))
    mb.box_min((0.75, 0.95, HZ - 0.3), (2.45, 1.0, HZ), trim)
    # family photos on the front wall and a mirror by the stairs
    for x, c in ((-1.4, "#ff8fa3"), (3.0, "#9be27a")):
        mb.box((x, 1.85, HZ - 0.04), (0.6, 0.75, 0.04), trim)
        mb.box((x, 1.85, HZ - 0.07), (0.46, 0.6, 0.02), hex_color(c))
    mb.box((-4.95, 1.6, -3.2), (0.04, 1.2, 0.7), hex_color("#9fb8d8"))
    mb.box((-4.97, 1.6, -3.2), (0.03, 1.3, 0.8), WOOD)
    # cushions and a side table with a mug on the couch
    cx, _, cz = COUCH_LOCAL
    for dz, c in ((1.0, "#f2c94c"), (-1.0, "#eb5757")):
        mb.box((cx + 0.2, 0.7, cz + dz), (0.2, 0.4, 0.4), hex_color(c))
    mb.box((cx - 0.1, 0.3, cz + 1.9), (0.5, 0.6, 0.5), WOOD)
    mb.cylinder((cx - 0.1, 0.68, cz + 1.9), 0.07, 0.16, hex_color("#f2f2f2"), segments=8)
    # game controller and snacks on the coffee table
    mb.box((-1.6, 0.53, cz + 0.3), (0.25, 0.06, 0.15), hex_color("#1f1f26"))
    mb.box((-1.5, 0.56, cz - 0.4), (0.3, 0.12, 0.2), hex_color("#e74c3c"))


def door_mesh() -> np.ndarray:
    mb = MeshBuilder()
    with mb.transform(scale(SXZ, SY, SXZ)):
        mb.box((DOOR_W / 2, DOOR_H / 2, 0.0), (DOOR_W, DOOR_H, 0.07), hex_color("#7a3b2e"))
        for py in (0.55, 1.55):  # raised panels
            mb.box((DOOR_W / 2, py, -0.045), (DOOR_W * 0.7, 0.7, 0.03), hex_color("#6a3226"))
        mb.box((DOOR_W - 0.15, 1.05, -0.07), (0.08, 0.08, 0.06), hex_color("#e8d27a"))
        mb.box((DOOR_W / 2, 1.75, -0.06), (0.06, 0.06, 0.03), hex_color("#e8d27a"))  # peephole
    return mb.build()


def tv_mesh() -> np.ndarray:
    mb = MeshBuilder()
    mb.box((0.0, 0.0, 0.0), (0.04, 0.95 * SY, 1.75 * SXZ), hex_color("#9fd8ff"))
    return mb.build()


def lamp_mesh() -> np.ndarray:
    mb = MeshBuilder()
    mb.cone((0, 0, 0), 0.3, 0.35, hex_color("#ffd08a"), segments=8)
    return mb.build()


NEON_PINK = hex_color("#ff2bd6")
NEON_CYAN = hex_color("#22e6ff")
NEON_RED = hex_color("#ff2a3a")


def neon_mesh() -> np.ndarray:
    """Glowing edge strips for the neon look (drawn with the emissive material)."""
    mb = MeshBuilder()
    with mb.transform(scale(SXZ, SY, SXZ)):
        e = 0.035
        y = H - 0.06
        # ceiling edges: pink on the long walls, cyan on the short ones
        mb.box_min((-HX + 0.02, y, HZ - 0.06), (HX - 0.02, y + e, HZ - 0.02), NEON_PINK)
        mb.box_min((-HX + 0.02, y, -0.56), (HX - 0.02, y + e, -0.5), NEON_PINK)  # gallery opening edge
        mb.box_min((-HX + 0.02, y, -HZ + 0.02), (-HX + 0.06, y + e, HZ - 0.02), NEON_CYAN)
        mb.box_min((HX - 0.06, y, -HZ + 0.02), (HX - 0.02, y + e, HZ - 0.02), NEON_CYAN)
        # floor strips along the walls
        mb.box_min((-HX + 0.03, 0.13, -HZ + 0.03), (-HX + 0.06, 0.16, HZ - 0.03), NEON_PINK)
        mb.box_min((-2.3, 0.13, HZ - 0.06), (HX - 0.03, 0.16, HZ - 0.03), NEON_CYAN)
        # vertical corner strips
        for x, z, c in ((-HX + 0.04, HZ - 0.04, NEON_CYAN), (HX - 0.04, HZ - 0.04, NEON_PINK),
                        (HX - 0.04, -0.6, NEON_CYAN), (-HX + 0.04, -HZ + 0.04, NEON_PINK)):
            mb.box_min((x - 0.02, 0.0, z - 0.02), (x + 0.02, H, z + 0.02), c)
        # door frame outline
        mb.box_min((-3.72, 0.0, HZ - 0.1), (-3.68, DOOR_H + 0.12, HZ - 0.07), NEON_RED)
        mb.box_min((-2.32, 0.0, HZ - 0.1), (-2.28, DOOR_H + 0.12, HZ - 0.07), NEON_RED)
        mb.box_min((-3.72, DOOR_H + 0.08, HZ - 0.1), (-2.28, DOOR_H + 0.12, HZ - 0.07), NEON_RED)
        # stair nosing lights (each step edge glows)
        steps = 9
        for k in range(steps):
            x0 = -2.6 + k * (3.6 / steps)
            y1 = (k + 1) * H / steps
            mb.box_min((x0, y1 + 0.005, -2.66), (x0 + 3.6 / steps, y1 + 0.03, -2.6), NEON_CYAN)
        # banister and gallery railing glow
        mb.box((-0.8, 1.95, -2.6), (4.2, 0.03, 0.03), NEON_PINK)
        mb.box((3.0, H + 1.05, -0.55), (4.0, 0.03, 0.03), NEON_PINK)
        # TV backlight and an LED strip under the couch
        mb.box_min((-HX + 0.03, 0.75, 0.55), (-HX + 0.05, 1.95, 2.65), NEON_CYAN)
        cx, _, cz = COUCH_LOCAL
        mb.box_min((cx - 0.5, 0.02, cz - 1.3), (cx - 0.47, 0.05, cz + 1.3), NEON_PINK)
    return mb.build()
