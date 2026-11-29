"""Wilderness outpost for "rules job" stories: a ranger station deep in an old pine forest.

Exterior: a clearing with a log cabin (porch, lantern, woodpile, generator, water barrel), a radio mast
with a red beacon, an old fire lookout tower with zig-zag stairs, a ranger pickup, a dirt road with a
gate and warning signs, a dark pond, fallen trees, rocks, ferns and a ring of tall pines and distant
mountains. Interior (a separate room so cameras never fight the outside geometry): log walls, ceiling
beams, a desk with a big shortwave radio, logbook and lamp, a bunk, a wood stove, map, calendar with
crossed-out days, shelves with cans, the previous ranger's jacket on a hook and a window to the forest.
"""

from __future__ import annotations

import math

import numpy as np

from .mesh import MeshBuilder, hex_color, rotate_y, translate, vary
from .props import PALETTE

WILD = np.array([-1500.0, 0.0, -1500.0])
CABIN_LOCAL = np.array([0.0, 0.0, 12.0])  # cabin centre; the door faces -z (towards the road)
CABIN_W, CABIN_D = 10.0, 7.0
PORCH_LOCAL = np.array([0.0, 0.35, 7.2])
TOWER_LOCAL = np.array([-22.0, 0.0, -4.0])
TOWER_TOP = 15.0
MAST_LOCAL = np.array([8.5, 0.0, 15.0])
POND_LOCAL = np.array([34.0, 0.0, -22.0])
TRAIL_DIR = np.array([0.6, 0.0, 0.8])  # a trail from the clearing into the forest (already unit length)

# interior (a separate set inside the same district)
ROOM_LOCAL = np.array([220.0, 0.0, 0.0])
RX, RZ, RH = 4.2, 3.2, 2.9
DESK_LOCAL = np.array([-RX + 0.55, 0.0, -0.6])  # desk against the -x wall
RADIO_LOCAL = np.array([-RX + 0.42, 1.12, -0.6])
LANTERN_LOCAL = np.array([-RX + 0.6, 1.02, 0.45])
WINDOW_LOCAL = np.array([0.6, 1.55, RZ])  # window in the +z wall
DOOR_LOCAL = np.array([1.8, 0.0, -RZ])  # door in the -z wall
NOTE_LOCAL = np.array([-1.2, 1.6, -RZ + 0.03])  # the rules paper pinned on the -z wall
BUNK_LOCAL = np.array([RX - 0.6, 0.0, 0.6])  # a high bunk: you can hide underneath
BUNK_TOP = 1.05
STAIR_X0, STAIR_X1 = 1.5, 4.1  # attic stairs along the +z wall, rising towards +x
STAIR_Z0, STAIR_Z1 = 2.3, RZ - 0.05
STAIR_STEPS = 10
HATCH_LOCAL = np.array([3.6, RH + 0.9, (STAIR_Z0 + STAIR_Z1) / 2])  # inside the dark attic, above the opening

FLOOR = hex_color("#3e4a2a")
MOSS = hex_color("#4f6a34")
DIRT = hex_color("#7a6044")
LOG = hex_color("#7a4f2e")
LOG_DARK = hex_color("#5a3820")
ROOF = hex_color("#3c3a36")
STONE = hex_color("#8a877e")
PINE = [hex_color(c) for c in ("#2e5a3a", "#2a5034", "#35653f", "#244a30")]
WINDOW = PALETTE["window"]  # lit at night by the window_glow pass
NIGHT_GLASS = hex_color("#16203a")  # interior window glass (NOT the window colour, so it stays dark)


def world(local) -> np.ndarray:
    return WILD + np.asarray(local, dtype=np.float64)


def room(local) -> np.ndarray:
    return WILD + ROOM_LOCAL + np.asarray(local, dtype=np.float64)


ROOM_MIN = WILD + ROOM_LOCAL + np.array([-RX + 0.3, 0.3, -RZ + 0.3])
ROOM_MAX = WILD + ROOM_LOCAL + np.array([RX - 0.3, RH - 0.2, RZ - 0.3])


def _pine(mb: MeshBuilder, x, z, size, rng, dead=False):
    mb.cylinder((x, 1.2 * size, z), 0.3 * size, 2.4 * size, PALETTE["trunk"], segments=6, cap=False)
    if dead:
        mb.cylinder((x, 4.0 * size, z), 0.18 * size, 5.0 * size, hex_color("#5b4a3a"), segments=5)
        for k in range(3):
            a = rng.uniform(0, 6.28)
            with mb.transform(translate(x, (3.0 + k * 1.1) * size, z) @ rotate_y(a)):
                mb.box((0.6 * size, 0, 0), (1.3 * size, 0.1 * size, 0.1 * size), hex_color("#5b4a3a"))
        return
    green = vary(PINE[int(rng.integers(len(PINE)))], rng, 0.03)
    with mb.swaying(0.35):
        for i, (r, h) in enumerate(((2.2, 3.0), (1.8, 2.7), (1.4, 2.4), (0.9, 2.0))):
            mb.cone((x, (1.8 + i * 1.6) * size, z), r * size, h * size, vary(green, rng, 0.02), segments=7, rng=rng,
                    jitter=0.12)


def _rock(mb, x, z, s, rng):
    mb.icosphere((x, 0.2 * s, z), s, vary(STONE, rng, 0.06), rng=rng, jitter=0.25, squash=(1.3, 0.7, 1.0))


def _fern(mb, x, z, rng):
    col = vary(hex_color("#3f7a3a"), rng, 0.05)
    for k in range(5):
        a = k / 5 * 6.28 + rng.uniform(-0.2, 0.2)
        with mb.transform(translate(x, 0.25, z) @ rotate_y(a)):
            mb.box((0.35, 0.05, 0), (0.7, 0.05, 0.16), col)


def _cabin(mb: MeshBuilder, obstacles):
    cx, _, cz = CABIN_LOCAL
    w, d, h = CABIN_W, CABIN_D, 3.4
    # stone foundation
    mb.box_min((cx - w / 2 - 0.2, 0, cz - d / 2 - 0.2), (cx + w / 2 + 0.2, 0.5, cz + d / 2 + 0.2), STONE)
    # stacked logs (alternating tones), with log ends sticking out at the corners
    y = 0.5
    k = 0
    while y < h:
        col = LOG if k % 2 == 0 else LOG_DARK
        mb.box_min((cx - w / 2, y, cz - d / 2), (cx + w / 2, y + 0.32, cz + d / 2), col)
        for sx in (-1, 1):
            for sz in (-1, 1):
                mb.box((cx + sx * (w / 2 + 0.15), y + 0.16, cz + sz * (d / 2 + 0.15)), (0.36, 0.3, 0.36),
                       hex_color("#a0703f"))
        y += 0.32
        k += 1
    # front: door, windows with shutters, lantern
    fz = cz - d / 2 - 0.03
    mb.box((cx - 1.6, 1.65, fz), (1.1, 2.3, 0.1), hex_color("#4a2c18"))
    mb.box((cx - 1.2, 1.6, fz - 0.07), (0.1, 0.1, 0.08), hex_color("#d9b65a"))
    for wx in (cx + 1.6, cx + 3.4):
        mb.box((wx, 2.1, fz), (1.2, 1.0, 0.1), WINDOW)
        mb.box((wx, 2.1, fz - 0.04), (0.06, 1.0, 0.05), LOG_DARK)
        mb.box((wx, 2.1, fz - 0.04), (1.2, 0.06, 0.05), LOG_DARK)
        for s in (-1, 1):
            mb.box((wx + s * 0.85, 2.1, fz - 0.03), (0.45, 1.15, 0.08), hex_color("#2f5a3a"))
    for sx in (-1, 1):  # side windows
        mb.box((cx + sx * (w / 2 + 0.03), 2.1, cz + 0.5), (0.1, 1.0, 1.2), WINDOW)
    # porch: deck, posts, railing, steps, roof
    pz0, pz1 = cz - d / 2 - 2.4, cz - d / 2
    mb.box_min((cx - w / 2, 0.25, pz0), (cx + w / 2, 0.45, pz1), hex_color("#8a6a48"))
    for x in np.arange(cx - w / 2, cx + w / 2 + 0.1, 0.45):
        mb.box_min((x, 0.451, pz0), (x + 0.03, 0.455, pz1), hex_color("#6a4e34"))
    for x in (cx - w / 2 + 0.15, cx - 0.6, cx + 0.6, cx + w / 2 - 0.15):
        mb.box((x, 1.85, pz0 + 0.15), (0.2, 2.8, 0.2), LOG_DARK)
    for x0, x1 in ((cx - w / 2 + 0.15, cx - 0.6), (cx + 0.6, cx + w / 2 - 0.15)):
        mb.box_min((x0, 1.25, pz0 + 0.1), (x1, 1.33, pz0 + 0.2), LOG_DARK)
        for x in np.arange(x0 + 0.3, x1, 0.4):
            mb.box((x, 0.85, pz0 + 0.15), (0.06, 0.8, 0.06), LOG_DARK)
    for k in range(2):
        mb.box((cx, 0.12 + k * 0.12, pz0 - 0.3 - k * 0.3), (1.2, 0.12, 0.3), hex_color("#7a5a3a"))
    with mb.transform(translate(cx, 3.25, (pz0 + pz1) / 2) @ rotate_y(0.0)):
        mb.box((0, 0, 0), (w + 0.4, 0.15, pz1 - pz0 + 0.3), ROOF)
    mb.box((cx - 0.6, 2.6, pz1 - 0.1), (0.25, 0.35, 0.25), WINDOW)  # porch lantern
    mb.box((cx - 0.6, 2.85, pz1 - 0.1), (0.32, 0.08, 0.32), hex_color("#2a2a2a"))
    # roof (ridge along x) with shingle bands and a stone chimney
    with mb.transform(translate(cx, h + 0.4, cz) @ rotate_y(math.pi / 2)):
        mb.gable_roof((0, 0, 0), d, w, 2.0, ROOF, overhang=0.8)
    mb.box((cx + 3.2, h + 1.6, cz + 1.2), (0.9, 3.4, 0.9), STONE)
    mb.box((cx + 3.2, h + 3.35, cz + 1.2), (1.05, 0.15, 1.05), hex_color("#6a675e"))
    # woodpile, chopping block with axe, water barrel, generator
    for k in range(4):
        mb.box((cx + w / 2 + 1.0, 0.25 + k * 0.4, cz - 1.0), (0.9, 0.38, 3.0), hex_color("#8a5a34") if k % 2 else
               hex_color("#9a6a40"))
    mb.box((cx + w / 2 + 1.0, 1.85, cz - 1.0), (1.1, 0.08, 3.2), ROOF)
    mb.cylinder((cx - w / 2 - 1.6, 0.35, cz - 3.0), 0.45, 0.7, hex_color("#8a6040"), segments=10)
    mb.box((cx - w / 2 - 1.6, 0.95, cz - 3.0), (0.08, 0.6, 0.08), hex_color("#5a3a20"))
    mb.box((cx - w / 2 - 1.6, 1.2, cz - 2.88), (0.05, 0.18, 0.3), hex_color("#b0b0b8"))
    mb.cylinder((cx - w / 2 - 0.6, 0.55, cz - 2.0), 0.4, 1.1, hex_color("#3a5a7a"), segments=10)
    mb.box((cx + w / 2 + 1.2, 0.5, cz + 2.6), (1.4, 1.0, 0.9), hex_color("#c9a227"))
    mb.box((cx + w / 2 + 1.2, 1.05, cz + 2.6), (1.0, 0.1, 0.6), hex_color("#2a2a2a"))
    obstacles.append((cx, cz, max(w, d) / 2 + 1.5, 7.0, -1.0))


def _mast(mb: MeshBuilder, obstacles):
    mx, _, mz = MAST_LOCAL
    hgt = 18.0
    for sx in (-1, 1):
        for sz in (-1, 1):
            mb.box((mx + sx * 0.4, hgt / 2, mz + sz * 0.4), (0.08, hgt, 0.08), hex_color("#b8b8c0"))
    for y in np.arange(0.8, hgt, 1.2):
        mb.box((mx, y, mz - 0.4), (0.85, 0.05, 0.05), hex_color("#b8b8c0"))
        mb.box((mx, y, mz + 0.4), (0.85, 0.05, 0.05), hex_color("#b8b8c0"))
        mb.box((mx - 0.4, y, mz), (0.05, 0.05, 0.85), hex_color("#b8b8c0"))
        mb.box((mx + 0.4, y, mz), (0.05, 0.05, 0.85), hex_color("#b8b8c0"))
    mb.box((mx, hgt + 1.2, mz), (0.06, 2.4, 0.06), hex_color("#d0d0d8"))
    mb.box((mx, hgt + 2.5, mz), (0.3, 0.3, 0.3), hex_color("#ff2a2a"))
    mb.box((mx + 0.3, hgt - 1.0, mz), (0.1, 1.4, 0.7), hex_color("#e0e0e8"))  # antenna panel
    obstacles.append((mx, mz, 1.5, hgt + 3.0, -1.0))


def _tower(mb: MeshBuilder, obstacles):
    tx, _, tz = TOWER_LOCAL
    top = TOWER_TOP
    half = 2.4
    wood = hex_color("#6e5032")
    for sx in (-1, 1):
        for sz in (-1, 1):
            mb.box((tx + sx * half, top / 2, tz + sz * half), (0.3, top, 0.3), wood)
    for y in np.arange(2.5, top, 3.0):  # cross braces
        for sz in (-1, 1):
            mb.box((tx, y, tz + sz * half), (half * 2, 0.15, 0.15), wood)
        for sx in (-1, 1):
            mb.box((tx + sx * half, y, tz), (0.15, 0.15, half * 2), wood)
        with mb.transform(translate(tx, y + 1.5, tz - half) @ rotate_y(0.0)):
            for s in (-1, 1):
                c, sn = math.cos(s * 0.55), math.sin(s * 0.55)
                rot = np.array([[c, -sn, 0, 0], [sn, c, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1]])
                with mb.transform(rot):
                    mb.box((0, 0, 0), (half * 2.3, 0.1, 0.1), wood)
    # zig-zag stairs on the +x side
    flights = 5
    for f in range(flights):
        y0 = f * top / flights
        direction = 1 if f % 2 == 0 else -1
        for s in range(8):
            yy = y0 + (s + 1) * top / flights / 8
            zz = tz + direction * (-half + 0.3 + s * (2 * half - 0.6) / 8)
            mb.box((tx + half + 0.7, yy, zz), (1.0, 0.1, 0.45), hex_color("#8a6a48"))
        mb.box((tx + half + 0.7, y0 + top / flights, tz + direction * half), (1.1, 0.12, 1.0), hex_color("#7a5a3a"))
        mb.box((tx + half + 1.2, y0 + top / flights / 2 + 0.6, tz), (0.06, 0.06, 2 * half), hex_color("#5a3a20"))
    # cabin on top
    mb.box_min((tx - half - 0.4, top, tz - half - 0.4), (tx + half + 0.4, top + 0.25, tz + half + 0.4), wood)
    mb.box_min((tx - half - 0.2, top + 0.25, tz - half - 0.2), (tx + half + 0.2, top + 1.2, tz + half + 0.2),
               hex_color("#8a6a48"))
    for sx, sz, wsize in ((0, -1, (2 * half, 1.2, 0.1)), (0, 1, (2 * half, 1.2, 0.1)), (-1, 0, (0.1, 1.2, 2 * half)),
                          (1, 0, (0.1, 1.2, 2 * half))):
        mb.box((tx + sx * (half + 0.2), top + 1.85, tz + sz * (half + 0.2)), wsize, WINDOW)
    for sx in (-1, 1):
        for sz in (-1, 1):
            mb.box((tx + sx * (half + 0.2), top + 1.85, tz + sz * (half + 0.2)), (0.2, 1.3, 0.2), wood)
    mb.box_min((tx - half - 0.6, top + 2.45, tz - half - 0.6), (tx + half + 0.6, top + 2.6, tz + half + 0.6), ROOF)
    mb.cone((tx, top + 2.6, tz), half * 1.6, 1.6, ROOF, segments=4)
    obstacles.append((tx, tz, half + 1.6, top + 4.5, -1.0))


def _truck(mb: MeshBuilder):
    x, z = 9.0, -3.0
    col = hex_color("#3f5a3a")
    with mb.transform(translate(x, 0, z) @ rotate_y(0.5)):
        mb.box((0, 0.95, 0), (4.8, 0.9, 2.0), col)
        mb.box((-0.6, 1.8, 0), (1.8, 0.85, 1.9), col)
        mb.box((-0.6, 1.8, 0), (1.82, 0.6, 1.92), NIGHT_GLASS)
        mb.box((1.3, 1.45, 0), (2.0, 0.1, 2.0), hex_color("#2f4a2e"))  # bed edge
        mb.box((2.42, 1.0, 0.65), (0.05, 0.2, 0.3), hex_color("#ff3030"))
        mb.box((2.42, 1.0, -0.65), (0.05, 0.2, 0.3), hex_color("#ff3030"))
        mb.box((-2.42, 1.0, 0.6), (0.05, 0.25, 0.4), hex_color("#fff2b0"))
        mb.box((-2.42, 1.0, -0.6), (0.05, 0.25, 0.4), hex_color("#fff2b0"))
        for wx in (-1.5, 1.5):
            for wz in (-1.0, 1.0):
                mb.cylinder((wx, 0.5, wz), 0.5, 0.35, hex_color("#1a1a1a"), segments=10, axis="z")
        mb.box((-0.6, 1.25, 1.01), (0.9, 0.5, 0.02), hex_color("#e8d27a"))  # door emblem


def _gate(mb: MeshBuilder):
    z = -34.0
    for x in (-4.5, 4.5):
        mb.box((x, 1.2, z), (0.3, 2.4, 0.3), hex_color("#5a3a20"))
    mb.box((0, 1.1, z), (9.0, 0.18, 0.18), hex_color("#c9a227"))
    for x in np.arange(-4.0, 4.1, 1.0):
        mb.box((x, 1.1, z - 0.1), (0.5, 0.2, 0.02), hex_color("#1a1a1a"))
    for x, y, col in ((-6.0, 1.6, "#c0392b"), (6.0, 1.6, "#f2c232")):  # warning signs
        mb.box((x, 1.0, z), (0.12, 2.0, 0.12), hex_color("#5a3a20"))
        mb.box((x, y + 0.6, z - 0.08), (1.4, 0.9, 0.06), hex_color(col))
        mb.box((x, y + 0.6, z - 0.12), (1.0, 0.12, 0.02), hex_color("#ffffff"))
        mb.box((x, y + 0.4, z - 0.12), (0.8, 0.08, 0.02), hex_color("#ffffff"))


def _interior(mb: MeshBuilder, rng):
    """The station room, centred at ROOM_LOCAL."""
    with mb.transform(translate(*ROOM_LOCAL)):
        t = 0.25
        mb.box_min((-RX - t, -0.2, -RZ - t), (RX + t, 0.0, RZ + t), hex_color("#7a5a3c"))  # floor
        for z in np.arange(-RZ, RZ, 0.32):
            mb.box_min((-RX, 0.0, z), (RX, 0.01, z + 0.025), hex_color("#5e4430"))
        # ceiling with an opening above the attic stairs; above it: the pitch-black attic
        ox0 = STAIR_X0 - 0.1
        mb.box_min((-RX - t, RH, -RZ - t), (RX + t, RH + t, STAIR_Z0), hex_color("#5a3e28"))
        mb.box_min((-RX - t, RH, STAIR_Z0), (ox0, RH + t, RZ + t), hex_color("#5a3e28"))
        attic = hex_color("#040306")
        mb.box_min((ox0, RH + 2.4, STAIR_Z0), (RX + t, RH + 2.6, RZ + t), attic)
        mb.box_min((ox0 - 0.05, RH, STAIR_Z0 - 0.05), (RX + t, RH + 2.4, STAIR_Z0), attic)
        mb.box_min((ox0 - 0.05, RH, STAIR_Z0), (ox0, RH + 2.4, RZ + t), attic)
        mb.box_min((ox0, RH, RZ), (RX + t, RH + 2.4, RZ + t), attic)
        mb.box_min((RX, RH, STAIR_Z0), (RX + t, RH + 2.4, RZ + t), attic)
        for x in np.arange(-RX + 0.6, RX, 1.4):  # ceiling beams (they stop at the opening)
            z1 = STAIR_Z0 if x > ox0 else RZ
            mb.box_min((x - 0.11, RH - 0.24, -RZ), (x + 0.11, RH, z1), hex_color("#4a3020"))
        # log walls (horizontal bands); openings for the window (+z) and door (-z)
        y, k = 0.0, 0
        while y < RH:
            col = hex_color("#8a5a34") if k % 2 == 0 else hex_color("#74492a")
            yt = min(RH, y + 0.3)
            mb.box_min((-RX - t, y, -RZ), (-RX, yt, RZ), col)  # -x wall (desk)
            mb.box_min((RX, y, -RZ), (RX + t, yt, RZ), col)  # +x wall (bunk)
            wx0, wx1 = WINDOW_LOCAL[0] - 0.75, WINDOW_LOCAL[0] + 0.75
            if not (WINDOW_LOCAL[1] - 0.55 < (y + yt) / 2 < WINDOW_LOCAL[1] + 0.55):
                mb.box_min((-RX - t, y, RZ), (RX + t, yt, RZ + t), col)
            else:
                mb.box_min((-RX - t, y, RZ), (wx0, yt, RZ + t), col)
                mb.box_min((wx1, y, RZ), (RX + t, yt, RZ + t), col)
            dx0, dx1 = DOOR_LOCAL[0] - 0.55, DOOR_LOCAL[0] + 0.55
            if (y + yt) / 2 > 2.15:
                mb.box_min((-RX - t, y, -RZ - t), (RX + t, yt, -RZ), col)
            else:
                mb.box_min((-RX - t, y, -RZ - t), (dx0, yt, -RZ), col)
                mb.box_min((dx1, y, -RZ - t), (RX + t, yt, -RZ), col)
            y, k = yt, k + 1
        # window frame + cross (the glass is open: you see the forest)
        wx, wy, _ = WINDOW_LOCAL
        for dx in (-0.78, 0.78):
            mb.box((wx + dx, wy, RZ + 0.02), (0.08, 1.2, 0.3), hex_color("#e8e2d0"))
        for dy in (-0.58, 0.58):
            mb.box((wx, wy + dy, RZ + 0.02), (1.64, 0.08, 0.3), hex_color("#e8e2d0"))
        mb.box((wx, wy, RZ + 0.05), (0.05, 1.1, 0.05), hex_color("#e8e2d0"))
        mb.box((wx, wy, RZ + 0.05), (1.5, 0.05, 0.05), hex_color("#e8e2d0"))
        mb.box((wx, wy - 0.66, RZ - 0.1), (1.7, 0.06, 0.3), hex_color("#7a5a3c"))  # sill
        # door (closed, heavy) with a bar and three locks
        dx, _, dz = DOOR_LOCAL
        mb.box((dx, 1.05, dz + 0.03), (1.1, 2.1, 0.08), hex_color("#4a2c18"))
        mb.box((dx, 1.1, dz + 0.12), (1.3, 0.12, 0.1), hex_color("#3a3a40"))  # bar
        for yy in (0.8, 1.3, 1.7):
            mb.box((dx + 0.42, yy, dz + 0.1), (0.1, 0.1, 0.06), hex_color("#d9b65a"))
        # desk with radio, logbook and microphone
        x0, _, z0 = DESK_LOCAL
        mb.box((x0, 0.85, z0), (0.9, 0.08, 2.0), hex_color("#6a4a30"))
        for sx in (-0.38, 0.38):
            for sz in (-0.9, 0.9):
                mb.box((x0 + sx, 0.42, z0 + sz), (0.08, 0.84, 0.08), hex_color("#5a3e28"))
        rx, ry, rz = RADIO_LOCAL
        mb.box((rx, ry, rz), (0.5, 0.45, 0.9), hex_color("#3a3f3a"))  # radio body
        for dz_ in (-0.25, 0.0, 0.25):
            mb.cylinder((rx + 0.26, ry - 0.08, rz + dz_), 0.06, 0.04, hex_color("#d0d0d0"), segments=8, axis="x")
        mb.box((rx + 0.26, ry + 0.12, rz), (0.02, 0.06, 0.7), hex_color("#1a1a1a"))
        mb.box((x0 + 0.1, 0.92, z0 + 0.65), (0.06, 0.12, 0.06), hex_color("#2a2a2a"))  # mic stand
        mb.box((x0 + 0.1, 1.02, z0 + 0.65), (0.1, 0.1, 0.1), hex_color("#4a4a4a"))
        mb.box((x0 + 0.15, 0.9, z0 - 0.75), (0.35, 0.04, 0.5), hex_color("#2f4a7a"))  # logbook
        mb.box((x0 + 0.15, 0.925, z0 - 0.75), (0.32, 0.01, 0.47), hex_color("#f2ead2"))
        mb.box((x0 + 0.6, 0.5, z0), (0.5, 0.06, 0.5), hex_color("#5a3e28"))  # chair
        mb.box((x0 + 0.85, 0.85, z0), (0.06, 0.7, 0.5), hex_color("#5a3e28"))
        # wall map, calendar with crossed-out days, the rules paper (pinned)
        mb.box((-RX + 0.02, 1.85, 1.3), (0.03, 0.9, 1.3), hex_color("#d8cfa8"))
        for k in range(6):
            mb.box((-RX + 0.04, 1.6 + rng.uniform(0, 0.5), 0.8 + rng.uniform(0, 1.0)), (0.01, 0.06, 0.06),
                   hex_color("#c0392b"))
        mb.box((-RX + 0.04, 1.9, 1.3), (0.01, 0.03, 1.1), hex_color("#4f7a3a"))
        cx_, cy_ = 0.6, 1.75
        mb.box((cx_, cy_, -RZ + 0.03), (0.7, 0.8, 0.02), hex_color("#f2ead2"))
        for i in range(5):
            for j in range(4):
                if i * 4 + j < 17:
                    mb.box((cx_ - 0.25 + i * 0.12, cy_ + 0.22 - j * 0.15, -RZ + 0.05), (0.08, 0.02, 0.01),
                           hex_color("#c0392b"))
        nx, ny, _ = NOTE_LOCAL
        mb.box((nx, ny, -RZ + 0.03), (0.55, 0.75, 0.02), hex_color("#f4efd8"))
        for i in range(6):
            mb.box((nx, ny + 0.25 - i * 0.1, -RZ + 0.045), (0.42, 0.02, 0.005), hex_color("#5a5a5a"))
        mb.box((nx, ny + 0.36, -RZ + 0.05), (0.05, 0.05, 0.02), hex_color("#c0392b"))  # pin
        # bunk bed with blanket, wood stove with pipe, shelves with cans, jacket on a hook
        bx, _, bz = BUNK_LOCAL
        bt = BUNK_TOP
        mb.box((bx, bt, bz), (1.0, 0.18, 2.0), hex_color("#5a3e28"))
        for sx in (-0.45, 0.45):
            for sz in (-0.95, 0.95):
                mb.box((bx + sx, bt / 2, bz + sz), (0.1, bt, 0.1), hex_color("#4a3020"))
        mb.box((bx, bt + 0.15, bz), (0.9, 0.14, 1.9), hex_color("#b8b0a0"))
        mb.box((bx - 0.05, bt + 0.24, bz - 0.2), (0.85, 0.06, 1.2), hex_color("#7a2a2a"))
        mb.box((bx - 0.05, bt + 0.1, bz - 0.2), (0.88, 0.5, 0.04), hex_color("#7a2a2a"))  # blanket hangs down
        mb.box((bx, bt + 0.27, bz + 0.75), (0.6, 0.12, 0.35), hex_color("#e8e2d0"))
        # attic stairs and the black hatch above them
        run = (STAIR_X1 - STAIR_X0) / STAIR_STEPS
        rise = RH / STAIR_STEPS
        for k in range(STAIR_STEPS):
            x0 = STAIR_X0 + k * run
            mb.box_min((x0, (k + 1) * rise - 0.06, STAIR_Z0), (x0 + run + 0.02, (k + 1) * rise, STAIR_Z1),
                       hex_color("#8a6a48"))
            mb.box_min((x0, 0.0, STAIR_Z0 + 0.05), (x0 + 0.05, (k + 1) * rise - 0.06, STAIR_Z0 + 0.1),
                       hex_color("#4a3020"))
        for k in range(0, STAIR_STEPS, 2):  # banister posts
            x0 = STAIR_X0 + k * run
            mb.box((x0, (k + 1) * rise + 0.45, STAIR_Z0 + 0.03), (0.05, 0.9, 0.05), hex_color("#5a3e28"))
        hx, _, hz = HATCH_LOCAL
        mb.box_min((ox0 - 0.08, RH - 0.06, STAIR_Z0 - 0.08), (RX, RH, STAIR_Z0), hex_color("#3a2818"))  # hatch frame
        mb.box((RX - 0.55, 0.45, -1.9), (0.7, 0.9, 0.7), hex_color("#2a2a2e"))  # stove
        mb.box((RX - 0.55, 0.55, -1.54), (0.4, 0.3, 0.02), hex_color("#ff7a2a"))  # fire glow
        mb.cylinder((RX - 0.55, 1.9, -1.9), 0.12, 2.0, hex_color("#2a2a2e"), segments=8)
        for k, y in enumerate((1.95, 2.35)):
            mb.box((RX - 0.15, y, -0.4), (0.3, 0.05, 1.4), hex_color("#5a3e28"))
            for i in range(5):
                mb.cylinder((RX - 0.15, y + 0.1, -0.9 + i * 0.25), 0.07, 0.17,
                            hex_color(["#c0392b", "#d0d0d0", "#2e86c1", "#e67e22", "#27ae60"][(i + k) % 5]), segments=8)
        mb.box((-1.6, 1.85, -RZ + 0.06), (0.06, 0.06, 0.1), hex_color("#3a3a3a"))  # hook
        mb.box((-1.6, 1.45, -RZ + 0.12), (0.55, 0.8, 0.14), hex_color("#4f5a34"))  # the old ranger's jacket
        mb.box_min((-1.0, 0.005, -0.8), (1.4, 0.015, 1.2), hex_color("#6a2a2a"))  # rug
    for _ in range(80):  # the forest outside the window
        a = rng.uniform(0, 2 * math.pi)
        r = rng.uniform(7, 40)
        x, z = ROOM_LOCAL[0] + math.cos(a) * r, ROOM_LOCAL[2] + math.sin(a) * r
        if abs(x - ROOM_LOCAL[0]) < RX + 3 and abs(z - ROOM_LOCAL[2]) < RZ + 3:
            continue
        _pine(mb, x, z, rng.uniform(1.1, 1.8), rng)
    mb.box_min((ROOM_LOCAL[0] - 60, -0.25, ROOM_LOCAL[2] - 60), (ROOM_LOCAL[0] + 60, -0.05, ROOM_LOCAL[2] + 60), FLOOR)


def build_static(seed: int = 13) -> tuple[np.ndarray, list]:
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    obs: list = []
    with mb.transform(translate(*WILD)):
        mb.box_min((-1100, -0.3, -1100), (1100, 0.0, 1100), FLOOR)
        mb.cylinder((0, -0.28, 0), 30.0, 0.3, MOSS, segments=24)  # the clearing
        # dirt road from the gate to the cabin, a trail into the forest
        mb.box_min((-2.2, 0.0, -400), (2.2, 0.02, 4.0), DIRT)
        for z in np.arange(-398, 4, 3.0):
            for x in (-1.1, 1.1):
                mb.box_min((x - 0.3, 0.021, z), (x + 0.3, 0.025, z + 2.0), hex_color("#6a523a"))
        for k in range(60):
            p = TRAIL_DIR * (6 + k * 1.5)
            mb.box((p[0], 0.015, p[2]), (1.2, 0.02, 1.6), DIRT)
        _cabin(mb, obs)
        _mast(mb, obs)
        _tower(mb, obs)
        _truck(mb)
        _gate(mb)
        # pond with reeds
        px, _, pz = POND_LOCAL
        mb.cylinder((px, -0.05, pz), 9.0, 0.1, hex_color("#1c2c3a"), segments=18)
        mb.cylinder((px, -0.1, pz), 9.8, 0.1, hex_color("#5a4a34"), segments=18)
        for k in range(24):
            a = rng.uniform(0, 6.28)
            mb.box((px + math.cos(a) * 9.2, 0.6, pz + math.sin(a) * 9.2), (0.06, 1.2, 0.06), hex_color("#6a7a3a"))
        # fallen logs, rocks, ferns, stumps around the clearing
        for _ in range(10):
            a, r = rng.uniform(0, 6.28), rng.uniform(18, 29)
            x, z = math.cos(a) * r, math.sin(a) * r
            if abs(x) < 4 and z < 0:
                continue
            with mb.transform(translate(x, 0.35, z) @ rotate_y(rng.uniform(0, 3.14))):
                mb.cylinder((0, 0, 0), 0.35, 5.0, hex_color("#5a4030"), segments=7, axis="x")
        for _ in range(60):
            a, r = rng.uniform(0, 6.28), rng.uniform(14, 60)
            x, z = math.cos(a) * r, math.sin(a) * r
            if abs(x) < 4 and z < 4:
                continue
            _rock(mb, x, z, rng.uniform(0.4, 1.4), rng)
        for _ in range(260):
            a, r = rng.uniform(0, 6.28), rng.uniform(10, 70)
            x, z = math.cos(a) * r, math.sin(a) * r
            if abs(x) < 3 and z < 6:
                continue
            _fern(mb, x, z, rng)
        # forest: dense ring of tall pines, a few dead ones; keep road, trail and pond free
        for _ in range(2600):
            x, z = rng.uniform(-420, 420, 2)
            r = math.hypot(x, z)
            if r < 31 or (abs(x) < 6 and z < 0) or math.hypot(x - px, z - pz) < 12:
                continue
            along = x * TRAIL_DIR[0] + z * TRAIL_DIR[2]
            off = abs(-x * TRAIL_DIR[2] + z * TRAIL_DIR[0])
            if 0 < along < 100 and off < 3.5:
                continue
            if r > 160 and rng.random() < 0.55:
                continue
            _pine(mb, float(x), float(z), float(rng.uniform(1.3, 2.4)), rng, dead=rng.random() < 0.05)
        for k in range(16):  # mountains far away
            a = k / 16 * 6.28 + rng.uniform(-0.1, 0.1)
            d = rng.uniform(520, 760)
            mb.cone((math.cos(a) * d, -5, math.sin(a) * d), rng.uniform(200, 320), rng.uniform(180, 380),
                    vary(hex_color("#4a5a6a"), rng, 0.05), segments=7, rng=rng, jitter=0.15)
        _interior(mb, rng)
    obstacles = [(o[0] + WILD[0], o[1] + WILD[2], o[2], o[3], o[4]) for o in obs]
    return mb.build(), obstacles


def radio_glow_mesh() -> np.ndarray:
    mb = MeshBuilder()
    mb.box((0.0, 0.0, 0.0), (0.02, 0.14, 0.55), hex_color("#5dff8a"))  # the radio's display
    return mb.build()


def lantern_mesh() -> np.ndarray:
    mb = MeshBuilder()
    mb.box((0, 0, 0), (0.18, 0.26, 0.18), hex_color("#ffc46a"))
    return mb.build()


def door_gap_mesh() -> np.ndarray:
    """Warm light leaking under the front door (from the porch lantern)."""
    mb = MeshBuilder()
    mb.box((0.0, 0.0, 0.0), (1.05, 0.06, 0.02), hex_color("#ffe2a0"))
    return mb.build()


def door_feet_mesh() -> np.ndarray:
    """Two shadows in the light under the door: someone is standing right outside."""
    mb = MeshBuilder()
    for x in (-0.2, 0.18):
        mb.box((x, 0.0, 0.0), (0.22, 0.07, 0.03), hex_color("#050406"))
    return mb.build()


def eyes_mesh() -> np.ndarray:
    """Two tiny glints in the dark (the only thing you ever see of it)."""
    mb = MeshBuilder()
    for x in (-0.12, 0.12):
        mb.box((x, 0.0, 0.0), (0.08, 0.04, 0.08), hex_color("#e8f0ff"))
    return mb.build()
