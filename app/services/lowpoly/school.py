"""School district: a bright classroom and a big gym, built as closed interior sets.

Classroom (CLASS, 12 x 9 m, 3.4 m high): six rows of desks with chairs, books and pencil cases, a green
chalkboard with chalk writing, the teacher's desk with apple and laptop, a trash can in the front corner
(the target of the legendary paper-ball shot), big windows with sunlight and a schoolyard outside,
posters, a wall clock, shelves with a globe, a backpack on every chair, lockers in the back.

Gym (GYM, 30 x 18 m, 9 m high): wooden floor with court lines, two basketball hoops with backboards,
bleachers full of students along one side, banners, ceiling lights, score board.
"""

from __future__ import annotations

import math

import numpy as np

from .mesh import MeshBuilder, hex_color, rotate_y, translate, vary

SCHOOL = np.array([1500.0, 0.0, 1500.0])
CLASS_LOCAL = np.array([0.0, 0.0, 0.0])
CX, CZ, CH = 9.0, 6.5, 4.2  # classroom half sizes / height (big: the blocky kids are 2.3 m tall)
GYM_LOCAL = np.array([0.0, 0.0, 80.0])
GX, GZ, GH = 15.0, 9.0, 9.0

# classroom layout (local to the classroom centre). The board is on the -z wall, students face -z.
BOARD_Z = -CZ
DESK_ROWS = [-3.4, -1.4, 0.6, 2.6, 4.6]  # z of each desk row (front to back)
DESK_COLS = [-6.0, -3.0, 0.0, 3.0, 6.0]
TEACHER_DESK = np.array([-4.8, 0.0, -5.3])
TRASH = np.array([7.2, 0.0, -5.7])  # the trash can in the front right corner
TRASH_TOP = 0.75
BACK_SEAT = np.array([-3.0, 0.0, 4.6])  # the narrator's seat (last row)
LEGEND_SEAT = np.array([3.0, 0.0, 4.6])  # the quiet kid's seat (last row, other side)

# gym layout (local to the gym centre): hoops at both ends (x)
HOOP = np.array([GX - 1.6, 3.05, 0.0])  # rim centre of the +x hoop
HALF_COURT = np.array([0.0, 0.0, 0.0])

WALL = hex_color("#f2ead8")
WALL_LOW = hex_color("#9fc2d8")
FLOOR = hex_color("#c9b28a")
WOOD = hex_color("#b07a4a")
DESK = hex_color("#d8b68a")
METAL = hex_color("#6a7280")
BOARD = hex_color("#2f5a46")
CHALK = hex_color("#f4f4ee")
GYM_FLOOR = hex_color("#d9a65e")
LINE = hex_color("#ffffff")
WINDOW_SKY = hex_color("#bfe6ff")


def classroom(local) -> np.ndarray:
    return SCHOOL + CLASS_LOCAL + np.asarray(local, dtype=np.float64)


def gym(local) -> np.ndarray:
    return SCHOOL + GYM_LOCAL + np.asarray(local, dtype=np.float64)


CLASS_MIN = SCHOOL + CLASS_LOCAL + np.array([-CX + 0.3, 0.3, -CZ + 0.3])
CLASS_MAX = SCHOOL + CLASS_LOCAL + np.array([CX - 0.3, CH - 0.2, CZ - 0.3])
GYM_MIN = SCHOOL + GYM_LOCAL + np.array([-GX + 0.5, 0.3, -GZ + 0.5])
GYM_MAX = SCHOOL + GYM_LOCAL + np.array([GX - 0.5, GH - 0.5, GZ - 0.5])


def _desk(mb: MeshBuilder, x, z, rng, books=True):
    mb.box((x, 0.74, z), (1.2, 0.05, 0.62), DESK)
    for sx in (-0.55, 0.55):
        for sz in (-0.26, 0.26):
            mb.box((x + sx, 0.36, z + sz), (0.05, 0.72, 0.05), METAL)
    mb.box((x, 0.6, z - 0.05), (1.1, 0.03, 0.5), hex_color("#9aa0aa"))  # shelf under the top
    # chair behind the desk (students face -z)
    cz = z + 0.62
    mb.box((x, 0.45, cz), (0.48, 0.05, 0.45), hex_color("#3d7bd6"))
    mb.box((x, 0.78, cz + 0.22), (0.48, 0.5, 0.05), hex_color("#3d7bd6"))
    for sx in (-0.2, 0.2):
        for sz in (-0.18, 0.18):
            mb.box((x + sx, 0.22, cz + sz), (0.04, 0.44, 0.04), METAL)
    if books:
        col = vary(hex_color(["#e74c3c", "#2e86c1", "#27ae60", "#f1c40f", "#8e44ad"][int(rng.integers(5))]), rng, 0.05)
        mb.box((x - 0.25, 0.79, z), (0.32, 0.05, 0.42), col)
        mb.box((x - 0.25, 0.815, z), (0.3, 0.01, 0.4), hex_color("#f8f6ee"))
        mb.box((x + 0.3, 0.785, z + 0.1), (0.22, 0.04, 0.07), vary(hex_color("#f2c232"), rng, 0.1))  # pencil case
        # a backpack hanging on the chair
        bcol = vary(hex_color(["#d63a3a", "#2f6fd6", "#3aa66a", "#222428", "#f2c232"][int(rng.integers(5))]), rng, 0.05)
        mb.box((x + 0.27, 0.62, cz + 0.32), (0.32, 0.4, 0.16), bcol)


def _window(mb, x, z0, z1, y0, y1):
    """A window opening in the +x wall with frame and mullions."""
    mb.box_min((x - 0.02, y0, z0), (x + 0.02, y1, z1), WINDOW_SKY)
    for zz in np.arange(z0, z1 + 0.01, (z1 - z0) / 3):
        mb.box((x - 0.04, (y0 + y1) / 2, zz), (0.06, y1 - y0, 0.07), hex_color("#ffffff"))
    for yy in (y0, (y0 + y1) / 2, y1):
        mb.box((x - 0.04, yy, (z0 + z1) / 2), (0.06, 0.07, z1 - z0), hex_color("#ffffff"))
    mb.box((x - 0.16, y0 - 0.05, (z0 + z1) / 2), (0.32, 0.06, z1 - z0 + 0.2), hex_color("#ffffff"))  # sill


def _classroom(mb: MeshBuilder, rng):
    with mb.transform(translate(*CLASS_LOCAL)):
        t = 0.25
        mb.box_min((-CX - t, -0.2, -CZ - t), (CX + t, 0.0, CZ + t), FLOOR)
        for k, x in enumerate(np.arange(-CX, CX, 0.6)):  # floor tiles
            for j, z in enumerate(np.arange(-CZ, CZ, 0.6)):
                if (k + j) % 2 == 0:
                    mb.box_min((x, 0.0, z), (x + 0.6, 0.005, z + 0.6), hex_color("#c2aa80"))
        mb.box_min((-CX - t, CH, -CZ - t), (CX + t, CH + t, CZ + t), hex_color("#f8f6f0"))  # ceiling
        for x in (-5.0, 0.0, 5.0):  # ceiling lights
            for z in (-3.0, 0.5, 4.0):
                mb.box((x, CH - 0.04, z), (1.4, 0.06, 0.35), hex_color("#fffbe6"))
        # walls: blue lower band, cream above; +x wall gets three big windows
        for (a, b) in (((-CX - t, 0, -CZ - t), (CX + t, CH, -CZ)), ((-CX - t, 0, CZ), (CX + t, CH, CZ + t)),
                       ((-CX - t, 0, -CZ), (-CX, CH, CZ))):
            mb.box_min(a, b, WALL)
        mb.box_min((-CX, 0, -CZ + 0.001), (CX, 1.0, -CZ + 0.02), WALL_LOW)
        mb.box_min((-CX + 0.001, 0, -CZ), (-CX + 0.02, 1.0, CZ), WALL_LOW)
        mb.box_min((-CX, 0, CZ - 0.02), (CX, 1.0, CZ - 0.001), WALL_LOW)
        wx = CX
        ys = (1.1, 3.4)
        zs = [(-5.6, -2.6), (-1.5, 1.5), (2.6, 5.6)]
        mb.box_min((wx, 0, -CZ - t), (wx + t, ys[0], CZ + t), WALL)
        mb.box_min((wx, ys[1], -CZ - t), (wx + t, CH, CZ + t), WALL)
        edges = [-CZ - t] + [v for z0, z1 in zs for v in (z0, z1)] + [CZ + t]
        for k in range(0, len(edges), 2):
            mb.box_min((wx, ys[0], edges[k]), (wx + t, ys[1], edges[k + 1]), WALL)
        for z0, z1 in zs:
            _window(mb, wx + 0.01, z0, z1, *ys)
        mb.box_min((wx - 0.02, 0, -CZ), (wx - 0.001, 1.0, CZ), WALL_LOW)
        # chalkboard with writing, chalk tray, teacher's desk
        mb.box((0.6, 2.2, -CZ + 0.04), (7.6, 1.9, 0.06), hex_color("#5a3e28"))
        mb.box((0.6, 2.2, -CZ + 0.08), (7.4, 1.75, 0.03), BOARD)
        for k, (w, y) in enumerate(((4.2, 2.8), (3.2, 2.45), (4.8, 2.1), (2.4, 1.75))):
            mb.box((0.6 - 2.6 + w / 2, y, -CZ + 0.1), (w, 0.09, 0.01), CHALK)
        mb.box((0.6, 1.3, -CZ + 0.12), (7.4, 0.05, 0.12), hex_color("#7a5a3a"))
        mb.box((0.0, 1.34, -CZ + 0.12), (0.12, 0.03, 0.03), CHALK)
        tx, _, tz = TEACHER_DESK
        mb.box((tx, 0.78, tz), (1.8, 0.06, 0.85), WOOD)
        mb.box((tx, 0.38, tz - 0.38), (1.8, 0.76, 0.06), hex_color("#9a6a3a"))
        for sx in (-0.85, 0.85):
            mb.box((tx + sx, 0.38, tz), (0.06, 0.76, 0.8), hex_color("#9a6a3a"))
        mb.box((tx + 0.4, 0.82, tz), (0.5, 0.02, 0.35), hex_color("#2a2a30"))  # laptop
        mb.box((tx + 0.4, 0.98, tz - 0.17), (0.5, 0.32, 0.02), hex_color("#2a2a30"))
        mb.icosphere((tx - 0.5, 0.88, tz + 0.1), 0.08, hex_color("#d63a3a"))  # apple
        mb.box((tx - 0.1, 0.84, tz + 0.15), (0.3, 0.08, 0.22), hex_color("#f8f6ee"))  # papers
        # desks (the narrator's and the legend's seats are in the last row)
        for z in DESK_ROWS:
            for x in DESK_COLS:
                _desk(mb, x, z, rng)
        # the trash can (target) and a recycling bin next to it
        bx, _, bz = TRASH
        mb.cylinder((bx, 0.36, bz), 0.24, 0.72, hex_color("#4a5260"), segments=12, cap=False)
        mb.cylinder((bx, 0.01, bz), 0.24, 0.02, hex_color("#4a5260"), segments=12)
        mb.cylinder((bx, 0.735, bz), 0.255, 0.03, hex_color("#3a4050"), segments=12)
        for k in range(4):
            a = k * 1.7
            mb.icosphere((bx + 0.1 * math.cos(a), 0.12 + 0.05 * k, bz + 0.1 * math.sin(a)), 0.06, hex_color("#f8f6ee"))
        mb.box((bx - 0.65, 0.4, bz), (0.45, 0.8, 0.45), hex_color("#2f7a4a"))
        # wall clock, posters, flag, shelf with a globe, lockers along the back wall
        mb.cylinder((-5.0, 3.5, -CZ + 0.05), 0.35, 0.05, hex_color("#ffffff"), segments=16, axis="z")
        mb.box((-5.0, 3.6, -CZ + 0.09), (0.04, 0.22, 0.01), hex_color("#1a1a1a"))
        mb.box((-4.93, 3.5, -CZ + 0.09), (0.15, 0.04, 0.01), hex_color("#1a1a1a"))
        for z, c in ((-3.5, "#ffd84a"), (-1.0, "#6c8cff"), (1.5, "#3dd6c6"), (4.0, "#ff8fa3")):
            mb.box((-CX + 0.03, 2.4, z), (0.03, 1.2, 0.9), hex_color(c))
            mb.box((-CX + 0.05, 2.65, z), (0.01, 0.1, 0.65), hex_color("#ffffff"))
            mb.box((-CX + 0.05, 2.25, z), (0.01, 0.4, 0.5), hex_color("#ffffff"))
        mb.box((-CX + 0.25, 1.1, 0.5), (0.45, 0.06, 1.6), WOOD)
        mb.box((-CX + 0.25, 0.55, 0.5), (0.45, 1.1, 0.05), WOOD)
        mb.icosphere((-CX + 0.25, 1.38, 0.2), 0.2, hex_color("#3d8bd6"))
        mb.icosphere((-CX + 0.27, 1.42, 0.22), 0.1, hex_color("#3aa66a"))
        for k in range(24):
            x = -7.6 + k * 0.6
            col = hex_color(["#d63a3a", "#2f6fd6", "#f2c232"][k % 3])
            mb.box((x, 0.95, CZ - 0.2), (0.56, 1.9, 0.35), col)
            mb.box((x, 1.5, CZ - 0.37), (0.4, 0.04, 0.01), hex_color("#1a1a1a"))
            mb.box((x + 0.18, 1.05, CZ - 0.38), (0.04, 0.12, 0.02), hex_color("#c0c0c8"))
        # door in the -x wall, front
        mb.box((-CX + 0.04, 1.35, -4.8), (0.06, 2.7, 1.3), hex_color("#8a5a34"))
        mb.box((-CX + 0.08, 2.1, -4.8), (0.02, 0.7, 0.45), WINDOW_SKY)
        mb.box((-CX + 0.1, 1.3, -4.3), (0.06, 0.06, 0.12), hex_color("#c0c0c8"))
    # the schoolyard outside the windows: grass, a fence, trees, sky (the sky comes from the mood)
    ox = CLASS_LOCAL[0] + CX
    mb.box_min((ox, -0.3, -60), (ox + 120, -0.01, 60), hex_color("#7ec850"))
    for z in np.arange(-40, 41, 2.0):
        mb.box((ox + 18, 0.75, z), (0.06, 1.5, 0.06), hex_color("#c0c0c8"))
    mb.box((ox + 18, 1.45, 0), (0.05, 0.05, 80), hex_color("#c0c0c8"))
    for k in range(18):
        z = -40 + k * 4.7 + rng.uniform(-1, 1)
        x = ox + rng.uniform(22, 40)
        mb.cylinder((x, 1.2, z), 0.25, 2.4, hex_color("#7a5236"), segments=6)
        mb.icosphere((x, 3.4, z), rng.uniform(1.5, 2.3), vary(hex_color("#4fa35a"), rng, 0.06), rng=rng, jitter=0.12)
    mb.box_min((ox + 3, 0.0, -8), (ox + 14, 0.02, 8), hex_color("#d86a4a"))  # running track
    for z in (-6.5, -3.0, 0.5, 4.0):
        mb.box_min((ox + 3, 0.021, z), (ox + 14, 0.03, z + 0.1), LINE)


def _hoop(mb: MeshBuilder, x, side):
    """Backboard, rim and net at x (side = +1 for the +x end)."""
    mb.box((x + side * 0.9, 4.2, 0), (0.25, 2.8, 0.25), hex_color("#2a2a30"))  # post
    mb.box((x + side * 0.5, 5.4, 0), (0.9, 0.2, 0.2), hex_color("#2a2a30"))
    mb.box((x + side * 0.12, 3.5, 0), (0.08, 1.1, 1.8), hex_color("#ffffff"))  # backboard
    mb.box((x + side * 0.1, 3.3, 0), (0.09, 0.5, 0.6), hex_color("#d63a3a"))
    mb.box((x + side * 0.1, 3.3, 0), (0.1, 0.42, 0.52), hex_color("#ffffff"))
    rx = x - side * 0.25
    for k in range(16):
        a = k / 16 * 2 * math.pi
        mb.box((rx + 0.23 * math.cos(a), 3.05, 0.23 * math.sin(a)), (0.06, 0.04, 0.06), hex_color("#ff6a1a"))
    for k in range(8):  # net strands
        a = k / 8 * 2 * math.pi
        mb.box((rx + 0.19 * math.cos(a), 2.85, 0.19 * math.sin(a)), (0.02, 0.38, 0.02), hex_color("#f4f4f4"))


def _gym(mb: MeshBuilder, rng):
    with mb.transform(translate(*GYM_LOCAL)):
        t = 0.4
        mb.box_min((-GX - t, -0.2, -GZ - t), (GX + t, 0.0, GZ + t), GYM_FLOOR)
        for z in np.arange(-GZ, GZ, 0.25):  # floor boards
            mb.box_min((-GX, 0.0, z), (GX, 0.004, z + 0.012), hex_color("#c98f4a"))
        # court lines: outline, centre line and circle, keys, three point arcs
        w = 0.06
        mb.box_min((-GX + 1, 0.005, -GZ + 1), (GX - 1, 0.008, -GZ + 1 + w), LINE)
        mb.box_min((-GX + 1, 0.005, GZ - 1 - w), (GX - 1, 0.008, GZ - 1), LINE)
        mb.box_min((-GX + 1, 0.005, -GZ + 1), (-GX + 1 + w, 0.008, GZ - 1), LINE)
        mb.box_min((GX - 1 - w, 0.005, -GZ + 1), (GX - 1, 0.008, GZ - 1), LINE)
        mb.box_min((-w / 2, 0.005, -GZ + 1), (w / 2, 0.008, GZ - 1), LINE)
        for k in range(40):
            a = k / 40 * 2 * math.pi
            mb.box((1.8 * math.cos(a), 0.006, 1.8 * math.sin(a)), (0.3, 0.003, 0.06), LINE)
        mb.cylinder((0, 0.004, 0), 0.6, 0.004, hex_color("#d63a3a"), segments=20)  # school logo dot
        for side in (-1, 1):
            kx = side * (GX - 1)
            mb.box_min((min(kx, kx - side * 5.8), 0.004, -2.45), (max(kx, kx - side * 5.8), 0.006, 2.45),
                       hex_color("#c0392b"))  # painted key
            for k in range(30):
                a = -math.pi / 2 + k / 29 * math.pi
                mb.box((kx - side * 6.7 * math.cos(a), 0.007, 6.7 * math.sin(a)), (0.06, 0.003, 0.75), LINE)
            _hoop(mb, side * (GX - 1.2), side)
        # walls with a coloured band, high windows, banners, score board
        for (a, b) in (((-GX - t, 0, -GZ - t), (GX + t, GH, -GZ)), ((-GX - t, 0, GZ), (GX + t, GH, GZ + t)),
                       ((-GX - t, 0, -GZ), (-GX, GH, GZ)), ((GX, 0, -GZ), (GX + t, GH, GZ))):
            mb.box_min(a, b, hex_color("#e8e2d6"))
        mb.box_min((-GX, 0, -GZ + 0.001), (GX, 1.8, -GZ + 0.03), hex_color("#2f5ad6"))
        mb.box_min((-GX, 0, GZ - 0.03), (GX, 1.8, GZ - 0.001), hex_color("#2f5ad6"))
        for x in np.arange(-GX + 2, GX - 1, 4.0):
            mb.box((x, GH - 1.5, -GZ + 0.03), (2.6, 1.6, 0.04), WINDOW_SKY)
            mb.box((x, GH - 1.5, GZ - 0.03), (2.6, 1.6, 0.04), WINDOW_SKY)
        for k, c in enumerate(("#d63a3a", "#f2c232", "#2f6fd6", "#3aa66a", "#8e44ad")):  # championship banners
            x = -8 + k * 4
            mb.box((x, GH - 3.6, -GZ + 0.05), (1.4, 2.0, 0.03), hex_color(c))
            mb.box((x, GH - 3.3, -GZ + 0.07), (0.9, 0.2, 0.01), hex_color("#ffffff"))
            mb.box((x, GH - 3.8, -GZ + 0.07), (0.6, 0.5, 0.01), hex_color("#ffffff"))
        mb.box((0, GH - 2.2, GZ - 0.2), (5.0, 2.2, 0.3), hex_color("#1a1a20"))  # score board
        for k, x in enumerate((-1.5, -0.6, 0.6, 1.5)):
            mb.box((x, GH - 2.2, GZ - 0.37), (0.6, 0.9, 0.02), hex_color("#ff3b30" if k < 2 else "#34c759"))
        for x in np.arange(-GX + 3, GX - 2, 6.0):  # ceiling lights
            for z in (-4.0, 4.0):
                mb.box((x, GH - 0.3, z), (2.4, 0.15, 0.6), hex_color("#fffbe6"))
        mb.box_min((-GX - t, GH, -GZ - t), (GX + t, GH + t, GZ + t), hex_color("#cfcac0"))
        for x in np.arange(-GX, GX + 0.1, 3.0):  # roof trusses
            mb.box((x, GH - 0.6, 0), (0.25, 0.4, 2 * GZ), hex_color("#9a958c"))
        # bleachers along the -z side (rows step up and back)
        for r in range(6):
            z = -GZ + 0.5 + r * 0.8
            y = 0.45 + r * 0.45
            mb.box_min((-GX + 3, 0.0, z), (GX - 3, y, z + 0.8), hex_color("#8a8f99"))
            mb.box_min((-GX + 3, y, z + 0.05), (GX - 3, y + 0.06, z + 0.5), hex_color("#c9a227"))
        # gym mats and a ball cart in the corner
        mb.box((-GX + 2.0, 0.15, GZ - 2.5), (2.0, 0.3, 3.0), hex_color("#2f6fd6"))
        mb.box((GX - 2.2, 0.5, GZ - 1.5), (1.0, 1.0, 0.6), hex_color("#5a5a62"))
        for k in range(5):
            mb.icosphere((GX - 2.5 + (k % 3) * 0.3, 1.15, GZ - 1.6 + (k // 3) * 0.25), 0.13, hex_color("#e06a1a"))


def build_static(seed: int = 17) -> tuple[np.ndarray, list]:
    rng = np.random.default_rng(seed)
    mb = MeshBuilder()
    with mb.transform(translate(*SCHOOL)):
        _classroom(mb, rng)
        _gym(mb, rng)
    return mb.build(), []


# --------------------------------------------------------------------------- #
# small props drawn per scene
# --------------------------------------------------------------------------- #


def paper_ball_mesh() -> np.ndarray:
    mb = MeshBuilder()
    mb.icosphere((0, 0, 0), 0.075, hex_color("#ffffff"), subdivisions=0)
    return mb.build()


def basketball_mesh() -> np.ndarray:
    mb = MeshBuilder()
    mb.icosphere((0, 0, 0), 0.13, hex_color("#e06a1a"), subdivisions=1)
    mb.box((0, 0, 0), (0.265, 0.015, 0.015), hex_color("#2a1a10"))
    mb.box((0, 0, 0), (0.015, 0.265, 0.015), hex_color("#2a1a10"))
    return mb.build()
