"""Turns a storyboard + scene durations into per-frame render state:
actors, camera, mood blending and lightning."""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np

from . import moods as mood_lib
from .actors import (
    NPC_VARIANTS,
    Actor,
    ActorLibrary,
    Building,
    Figure,
    Group,
    LinePath,
    Midpoint,
    Monster,
    Projectile,
    Prop,
    Vehicle,
)
from .camera import shot_camera
from .mesh import translate
from .renderer import Camera, Draw
from .storyboard import Scene, Storyboard
from . import interior, livingroom, skyline
from . import school as school_mod
from . import wild as wild_mod
from .world import HOME_POS, SETTINGS, World

INTERIOR_ACTIONS = {"bed", "sit_up", "noises", "doorway", "closet", "empty_doorway",
                    "doll_desk", "doll_floor", "doll_bed", "doll_behind"}
# where the doll is in each doll scene (room-local position, facing target)
DOLL_SPOTS = {
    "doll_desk": ((-2.25, 0.79, -3.35), (2.45, 0.0, -2.35)),
    "doll_floor": ((0.4, 0.02, -0.9), (2.45, 0.0, -2.35)),
    "doll_bed": ((2.45, 0.78, -1.15), (2.45, 0.0, -3.5)),
    "doll_behind": ((2.45, 0.83, -3.45), (2.45, 0.0, 0.0)),
}

MOOD_BLEND_SECONDS = 1.2
PEOPLE_ACTIONS = {"walk", "run", "crowd", "celebrate", "argue", "alone", "wave"}
VEHICLE_ACTIONS = {"convoy", "arrive", "drive", "bus"}
ROAD_Y = 0.07


class Marker(Actor):
    def __init__(self, position):
        self.position = np.asarray(position, dtype=np.float64)

    def draws(self, t):
        return []

    def focus(self, t):
        return self.position

    def forward(self, t):
        return np.array([1.0, 0.0, 0.0])


@dataclass
class PlannedScene:
    scene: Scene
    start: float
    end: float
    actor: Actor
    yaw: float
    scale: float
    mood_from: mood_lib.Mood
    mood_to: mood_lib.Mood
    flashes: list[float] = field(default_factory=list)
    shots: list[tuple[float, str, float]] = field(default_factory=list)  # (local start, shot, yaw)

    @property
    def duration(self) -> float:
        return self.end - self.start

    def shot_at(self, local: float) -> tuple[str, float, float, float]:
        """Return (shot, yaw, sub-shot progress 0..1, sub-shot local time)."""
        shots = self.shots or [(0.0, self.scene.shot, self.yaw)]
        idx = 0
        for i, (start, _, _) in enumerate(shots):
            if local >= start:
                idx = i
        start, shot, yaw = shots[idx]
        end = shots[idx + 1][0] if idx + 1 < len(shots) else self.duration
        return shot, yaw, (local - start) / max(end - start, 1e-6), local - start


# Shots that suit each kind of subject: used for the extra camera angles inside a scene
# (fast-paced shorts change the picture every ~2-3 seconds).
ALT_SHOTS = {
    "staged": ("low_angle", "closeup", "crane_up", "dolly_in"),
    "vehicle": ("drone_follow", "side_track", "chase_cam", "aerial_orbit"),
    "figure": ("medium", "player_cam", "closeup", "low_angle", "dolly_in"),
    "hold": (),
    "other": ("flyover", "aerial_orbit", "crane_up", "top_down"),
}
SUBSHOT_MIN = 1.8  # viral hits cut every ~1.4-2.6 s


def _subject_kind(actor: Actor) -> str:
    if isinstance(actor, Group):
        if actor.look is not None:
            return "staged"
        subject = actor.members[actor.focus_index]
        if isinstance(subject, Vehicle):
            return "vehicle"
        if isinstance(subject, Figure):
            return "figure"
    return "other"


def plan_subshots(primary: str, yaw: float, duration: float, actor: Actor, rng: np.random.Generator,
                  fast_cuts: bool = True) -> list[tuple[float, str, float]]:
    shots = [(0.0, primary, yaw)]
    if not fast_cuts:
        return shots
    count = max(1, min(4, round(duration / 2.3)))
    while count > 1 and duration / count < SUBSHOT_MIN:
        count -= 1
    if primary in ("medium_low", "pov"):  # keep this framing for the whole scene
        return shots
    options = [s for s in ALT_SHOTS[_subject_kind(actor)] if s != primary]
    rng.shuffle(options)
    for i in range(1, count):
        alt = options[(i - 1) % len(options)] if options else primary
        side = 1 if i % 2 else -1
        shots.append((duration * i / count, alt, yaw + side * float(rng.uniform(0.7, 1.4))))
    return shots


def _road_frame(setting_name: str):
    s = SETTINGS[setting_name]
    lane = 2.2
    if s.road_axis == "x":
        direction = np.array([1.0, 0.0, 0.0])
        point = np.array([s.stage[0], ROAD_Y, s.road_line + lane])
    else:
        direction = np.array([0.0, 0.0, -1.0])
        point = np.array([s.road_line + lane, ROAD_Y, s.stage[1]])
    if setting_name == "coast":
        direction = -direction
        point = np.array([s.stage[0] + 18, ROAD_Y, s.road_line - lane])
    return point, direction


def _npc(lib: ActorLibrary, rng: np.random.Generator) -> dict:
    return lib.figure(f"npc{int(rng.integers(NPC_VARIANTS))}")


def _flat(x: float, z: float) -> float:
    return 0.0


def build_actor(action: str, setting_name: str, duration: float, yaw: float, mood: str,
                lib: ActorLibrary, rng: np.random.Generator, ground=_flat, scene: Scene | None = None) -> tuple[Actor, float]:
    """Returns the actor group for a scene and a camera distance scale."""
    s = SETTINGS[setting_name]
    stage = np.array([s.stage[0], s.stage_y, s.stage[1]])
    hero = lib.figure(scene.hero_as if scene is not None and scene.hero_as else "hero")
    facing_cam = yaw  # figure heading that looks at a camera placed at `yaw`
    road_point, road_dir = _road_frame(setting_name)

    if setting_name == "coast" and action == "convoy":
        action = "arrive"

    if action in ("convoy", "arrive"):
        n = 5
        spacing = 21.0
        speed = 10.0
        members = []
        cargos = ["house0", "house1", "shop", "house2", "hall", "house3"]
        for i in range(n):
            key = lib.truck(i + int(rng.integers(3)), cargos[i % len(cargos)])
            if action == "convoy":
                lead = road_point - road_dir * (speed * duration / 2) + road_dir * spacing * (n / 2)
                path = LinePath(lead - road_dir * spacing * i, road_dir, speed)
            else:
                stop = speed * duration * 0.42
                path = LinePath(road_point - road_dir * (stop + spacing * i), road_dir, speed, stop_at=stop)
            members.append(Vehicle(key, path, phase=float(rng.uniform(0, 6))))
        return Group(members, focus_index=n // 2), 1.0

    if action == "drive":
        speed = 9.0
        path = LinePath(road_point - road_dir * speed * duration / 2, road_dir, speed)
        truck = Vehicle(lib.truck(0, "hero_house"), path)
        car = Vehicle(lib.car(3), LinePath(path.start - road_dir * 16, road_dir, speed))
        return Group([truck, car], 0), 0.6

    if action == "house_leaves":
        speed = 8.0
        path = LinePath(road_point - road_dir * speed * duration / 2, road_dir, speed)
        truck = Vehicle(lib.truck(int(rng.integers(7)), str(rng.choice(["house0", "house1", "house2", "house3"]))), path)
        watcher = Figure(_npc(lib, rng), road_point + np.array([road_dir[2], 0, -road_dir[0]]) * 9 + road_dir * 4,
                         anim="panic", face_target=road_point)
        return Group([truck, watcher], 0), 0.6

    if action == "bus":
        speed = 11.0
        path = LinePath(road_point - road_dir * speed * duration / 2, road_dir, speed)
        bus = Vehicle(lib.bus(), path, bounce=0.03)
        cars = [Vehicle(lib.car(i + 1), LinePath(path.start - road_dir * (14 + 9 * i), road_dir, speed)) for i in range(2)]
        return Group([bus] + cars, 0), 0.6

    if action in ("walk", "run"):
        speed = 1.5 if action == "walk" else 4.8
        heading = yaw + math.pi / 2 + 0.55
        d = np.array([math.sin(heading), 0.0, math.cos(heading)])
        start = stage - d * speed * duration / 2
        side = np.array([d[2], 0.0, -d[0]])
        if setting_name.startswith("city_"):  # walk along the sidewalk, the buddy on the building side
            from . import city as _cty
            street_dir = 1.0 if stage[2] - _cty.CITY[2] < 0 else -1.0
            d = np.array([1.0 if math.sin(yaw) < 0 else -1.0, 0.0, 0.0])
            start = stage - d * speed * duration / 2
            side = np.array([0.0, 0.0, -street_dir])
        members: list[Actor] = [Figure(hero, start, anim=action, path=LinePath(start, d, speed))]
        if action == "walk":
            buddy, size = (lib.figure("sister"), 0.72) if setting_name == "home" else (_npc(lib, rng), 1.0)
            if scene is not None and scene.partner:
                buddy, size = lib.figure(scene.partner), 1.0
            members.append(Figure(buddy, start + side * 1.7, anim="walk", phase=0.4, size=size,
                                  path=LinePath(start + side * 1.7, d, speed)))
        else:
            for i in range(3):
                p = start - d * (4 + 3 * i) + side * rng.uniform(-2.5, 2.5)
                members.append(Figure(_npc(lib, rng), p, anim="run", phase=float(rng.uniform(0, 3)),
                                      path=LinePath(p, d, speed * rng.uniform(0.92, 1.0))))
        return Group(members, 0), 0.45

    if action in ("crowd", "celebrate", "argue"):
        hheading = facing_cam + 0.35
        if setting_name.startswith("city_"):
            from . import city as _cty
            sz = 1.0 if stage[2] - _cty.CITY[2] < 0 else -1.0
            hheading = math.atan2((0.75 if math.sin(yaw) >= 0 else -0.75), sz)
        hero_fig = Figure(hero, stage, heading=hheading,
                          anim={"crowd": "talk", "celebrate": "cheer", "argue": "talk"}[action])
        members = [hero_fig]
        if action == "argue":
            for side in (-1, 1):
                ang = facing_cam + side * 1.1
                pos = stage + np.array([math.sin(ang), 0, math.cos(ang)]) * 3.2
                members.append(Figure(_npc(lib, rng), pos, anim="point", phase=float(rng.uniform(0, 3)), face_target=stage))
        else:
            count = 14 if action == "crowd" else 18
            spread = 1.2 if setting_name.startswith("city_") else 2.3  # keep the camera side free
            for i in range(count):
                ang = facing_cam + math.pi + rng.uniform(-spread, spread)
                r = rng.uniform(4.5, 10.0)
                pos = stage + np.array([math.sin(ang), 0, math.cos(ang)]) * r
                if setting_name.startswith("city_"):  # spread along the sidewalk, never into the street or a wall
                    from . import city as _cty
                    street_dir = 1.0 if stage[2] - _cty.CITY[2] < 0 else -1.0
                    cam_sign = 1.0 if math.sin(yaw) >= 0 else -1.0  # the street camera sits on this x side
                    side_x = rng.uniform(1.6, 7.5) * (-cam_sign if i % 4 else cam_sign * 0.6)
                    pos = stage + np.array([side_x, 0.0, -street_dir * rng.uniform(0.3, 2.2)])
                anim = "cheer" if action == "celebrate" else str(rng.choice(["idle", "talk", "point", "idle"]))
                members.append(Figure(_npc(lib, rng), pos, anim=anim, phase=float(rng.uniform(0, 5)), face_target=stage))
        return Group(members, 0), 0.5

    if action == "duo":
        friend_pos = stage + np.array([math.sin(facing_cam + 1.4), 0.0, math.cos(facing_cam + 1.4)]) * 2.4
        if setting_name.startswith("city_"):  # side by side on the sidewalk, not inside a facade
            friend_pos = stage + np.array([1.7, 0.0, 0.4])
        hero_fig = Figure(hero, stage.copy(), anim="talk", face_target=friend_pos)
        partner = scene.partner if scene is not None else ""
        friend = Figure(lib.figure(partner) if partner else _npc(lib, rng), friend_pos, anim="talk", phase=1.1,
                        face_target=stage, size=0.74 if partner in ("sister", "doll") else 1.0)
        if setting_name.startswith("city_"):  # side by side, both turned towards the street camera
            from . import city as _cty
            sz = 1.0 if stage[2] - _cty.CITY[2] < 0 else -1.0
            h_cam = math.atan2((0.75 if math.sin(yaw) >= 0 else -0.75), sz)
            hero_fig.face_target, hero_fig.heading = None, h_cam + 0.35
            friend.face_target, friend.heading = None, h_cam - 0.35
        if scene is not None and scene.say:
            friend.label, friend.label_locked, friend.label_style = scene.say, True, "speech_hero"
        extras = [Figure(_npc(lib, rng), stage + np.array([math.sin(a), 0, math.cos(a)]) * 9, anim="walk",
                         path=LinePath(stage + np.array([math.sin(a), 0, math.cos(a)]) * 9,
                                       np.array([math.cos(a), 0, -math.sin(a)]), 1.3), phase=float(i))
                  for i, a in enumerate(rng.uniform(0, 2 * math.pi, 3))]
        return Group([hero_fig, friend] + extras, 0), 0.5

    if action in KRAMPUS_ACTIONS:
        return _krampus_scene(action, stage, duration, yaw, mood, lib, rng, hero, scene)

    if action == "speak_freeze":  # the narrator speaks a word and the person in front of them turns to stone
        say = (scene.say if scene is not None else "") or "HELLO"
        hero_fig = Figure(hero, stage.copy(), anim="talk", label=say, label_style="speech_hero", label_locked=True,
                          heading=facing_cam + math.pi)
        fw = np.array([math.sin(facing_cam + math.pi), 0.0, math.cos(facing_cam + math.pi)])
        victim = Figure(_npc(lib, rng), stage + fw * 3.2, anim="talk", face_target=stage, label="HUSS",
                        label_style="speech", label_locked=True, freeze_at=duration * 0.5)
        crowd = []
        for i in range(10):
            ang = facing_cam + math.pi + rng.uniform(-1.6, 1.6)
            p = stage + np.array([math.sin(ang), 0, math.cos(ang)]) * rng.uniform(4.0, 10.0)
            crowd.append(Figure(_npc(lib, rng), p, anim=str(rng.choice(["idle", "talk"])), phase=float(rng.uniform(0, 3)),
                                face_target=stage))
        return Group([hero_fig, victim] + crowd, 0, look=victim, look_ratio=0.6), 0.45

    if action in ("freeze_one", "new_kid", "unfreeze", "statues"):
        say = (scene.say if scene is not None else "") or "HELLO"
        reply = (scene.reply if scene is not None else "") or "THANK YOU"

        def bystanders(n, center, r0, r1, look_at=None, anims=("idle", "talk", "idle")):
            out = []
            for i in range(n):
                ang = facing_cam + math.pi + rng.uniform(-2.4, 2.4)
                p = center + np.array([math.sin(ang), 0.0, math.cos(ang)]) * rng.uniform(r0, r1)
                out.append(Figure(_npc(lib, rng), p, anim=str(rng.choice(anims)), phase=float(rng.uniform(0, 4)),
                                  face_target=center if look_at is None else look_at))
            return out

        if action == "freeze_one":
            breaker = Figure(_npc(lib, rng), stage.copy(), heading=facing_cam, anim="talk", label=say,
                             label_style="danger", label_locked=True, freeze_at=duration * 0.45)
            hero_fig = Figure(hero, stage + np.array([math.sin(facing_cam + 1.2), 0, math.cos(facing_cam + 1.2)]) * 4.0,
                              anim="idle", face_target=stage)
            return Group([breaker, hero_fig] + bystanders(13, stage, 3.5, 9.0), 0), 0.45
        if action == "new_kid":
            d = np.array([math.sin(facing_cam + math.pi / 2), 0.0, math.cos(facing_cam + math.pi / 2)])
            start = stage - d * 7.0
            finn = Figure(lib.figure("finn"), start, anim="walk", label=say, label_style="speech_hero",
                          label_locked=True, path=LinePath(start, d, 1.6, stop_at=6.0))
            hero_fig = Figure(hero, stage + d * 3.5 + np.array([math.sin(facing_cam), 0, math.cos(facing_cam)]) * 1.5,
                              anim="idle", face_target=stage)
            crowd = bystanders(12, stage, 4.0, 9.5, look_at=stage)
            return Group([finn, hero_fig] + crowd, 0), 0.45
        if action == "unfreeze":
            statue = Figure(_npc(lib, rng), stage.copy(), heading=facing_cam + 0.6, anim="point", label_locked=True,
                            freeze_at=-1.0, unfreeze_at=duration * 0.55, label_unfrozen=reply, label_style="speech")
            side = np.array([math.sin(facing_cam - 1.1), 0, math.cos(facing_cam - 1.1)])
            finn = Figure(lib.figure("finn"), stage + side * 1.8, anim="talk", label=say, label_style="speech_hero",
                          label_locked=True, face_target=stage)
            hero_fig = Figure(hero, stage + side * 4.2 + np.array([math.sin(facing_cam), 0, math.cos(facing_cam)]) * 2,
                              anim="idle", face_target=stage)
            return Group([statue, finn, hero_fig] + bystanders(6, stage, 7.0, 11.0), 0), 0.4
        # statues: a square of switched-off people
        members: list[Actor] = [Figure(hero, stage.copy(), anim="walk", path=LinePath(
            stage - np.array([math.sin(facing_cam + 1.57), 0, math.cos(facing_cam + 1.57)]) * 4,
            np.array([math.sin(facing_cam + 1.57), 0, math.cos(facing_cam + 1.57)]), 1.0))]
        for i in range(9):
            ang = rng.uniform(0, 2 * math.pi)
            p = stage + np.array([math.sin(ang), 0, math.cos(ang)]) * rng.uniform(3.0, 10.0)
            members.append(Figure(_npc(lib, rng), p, heading=float(rng.uniform(0, 6.3)),
                                  anim=str(rng.choice(["talk", "point", "wave", "walk"])), freeze_at=-1.0,
                                  label_locked=True, phase=float(rng.uniform(0, 3))))
        members += bystanders(5, stage, 10.0, 14.0, anims=("walk", "idle"))
        return Group(members, 0), 0.5

    if action in ("alone", "wave"):
        sad = mood in ("storm", "night", "overcast")
        anim = "wave" if action == "wave" else ("sad" if sad else "idle")
        heading = facing_cam
        if setting_name.startswith("city_"):  # face the street (where the camera is), a little diagonal
            from . import city as _cty
            sz = 1.0 if stage[2] - _cty.CITY[2] < 0 else -1.0
            heading = math.atan2((0.75 if math.sin(yaw) >= 0 else -0.75), sz)
        return Group([Figure(hero, stage, heading=heading, anim=anim)], 0), 0.4

    if action in ("build", "collapse"):
        ang = facing_cam + math.pi + 0.5
        site = stage + np.array([math.sin(ang), 0, math.cos(ang)]) * 14
        key = lib.building("tower" if action == "build" else "house")
        building = Building(key, site, heading=float(rng.uniform(-0.3, 0.3)),
                            mode="rise" if action == "build" else "collapse", duration=duration)
        watcher = Figure(hero, stage, anim="point" if action == "build" else "panic", face_target=site)
        group = Group([building, watcher], 1)
        return group, 0.7

    toward_cam = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    away = -toward_cam

    def giant(pos, heading=0.0, anim="walk", path=None, size=5.0):
        pos = np.zeros(3) if pos is None else pos
        variant = (scene.variant if scene is not None and scene.variant else None)
        return Monster(lib.monster(variant), np.asarray(pos, dtype=np.float64), heading=heading, size=size,
                       anim=anim, path=path, phase=float(rng.uniform(0, 3)), ground=ground)

    def face(src, dst) -> float:
        d = np.asarray(dst) - np.asarray(src)
        return math.atan2(d[0], d[2])

    if action == "chase":
        n, spacing, speed = 5, 21.0, 10.0
        lead = road_point - road_dir * (speed * duration / 2) + road_dir * spacing * (n / 2)
        members: list[Actor] = []
        cargos = ["house0", "house1", "shop", "house2", "hall"]
        for i in range(n):
            members.append(Vehicle(lib.truck(i + int(rng.integers(3)), cargos[i]),
                                   LinePath(lead - road_dir * spacing * i, road_dir, speed), phase=float(rng.uniform(0, 6))))
        members.append(giant(None, path=LinePath(lead - road_dir * (spacing * n + 75), road_dir, speed)))
        return Group(members, focus_index=n // 2), 1.0

    if action == "monster":
        pos = stage + away * 95
        monster = giant(pos, heading=face(pos, stage), anim="roar")
        viewer = Marker(stage + np.array([0.0, 1.6, 0.0]))
        head = Marker(np.array([pos[0], ground(pos[0], pos[2]) + 38.0, pos[2]]))
        return Group([monster, viewer, head], 1, look=head), 1.6

    bus_heading_dir = road_dir
    if action in ("breakdown", "panic", "standoff"):
        bus = Vehicle(lib.school_bus(), LinePath(road_point.copy(), bus_heading_dir, 0.0), bounce=0.0)
        if action == "breakdown":
            hero_fig = Figure(hero, road_point + toward_cam * 5 + bus_heading_dir * 3, anim="point",
                              face_target=road_point)
            m_pos = road_point + away * 230
            monster = giant(m_pos, path=LinePath(m_pos, -away, 3.0))
            return Group([bus, hero_fig, monster], 0), 1.3
        if action == "panic":
            members = [bus]
            hero_pos = road_point + toward_cam * 6
            members.append(Figure(hero, hero_pos, anim="panic", face_target=road_point + away * 100))
            for i in range(16):
                ang = rng.uniform(0, 2 * math.pi)
                d = np.array([math.sin(ang), 0.0, math.cos(ang)])
                start = road_point + d * rng.uniform(3, 9) + toward_cam * 3
                members.append(Figure(_npc(lib, rng), start, anim="panic", phase=float(rng.uniform(0, 3)),
                                      path=LinePath(start, d, float(rng.uniform(2.5, 4.5)))))
            m_pos = road_point + away * 120
            monster = giant(m_pos, path=LinePath(m_pos, toward_cam, 4.0))
            members.append(monster)
            return Group(members, 0, look=monster), 0.9
        # standoff: the hero stands on the road in front of the school, the giant faces both
        hero_pos = road_point + bus_heading_dir * 11 + toward_cam * 1.5
        m_pos = hero_pos + bus_heading_dir * 40 + away * 8
        hero_fig = Figure(hero, hero_pos, heading=face(hero_pos, m_pos), anim="idle")
        monster = giant(m_pos, heading=face(m_pos, hero_pos), anim="lean")
        return Group([bus, hero_fig, monster], 1, look=monster), 1.2

    if setting_name == "livingroom" or action in LR_ACTIONS:
        return _livingroom_scene(action, duration, lib, rng, hero, scene)

    if setting_name == "bedroom" or action in INTERIOR_ACTIONS:
        return _bedroom_scene(action, duration, lib, rng, hero)

    if action in SCHOOL_ACTIONS:
        return _school_scene(action, duration, lib, rng, hero, scene)

    if action in WILD_ACTIONS:
        return _wild_scene(action, duration, lib, rng, hero, scene)

    if action in CITY_ACTIONS:
        return _city_scene(action, stage, duration, facing_cam, lib, rng, hero, scene)

    if action in SKYLINE_ACTIONS:
        return _skyline_scene(action, setting_name, stage, duration, yaw, mood, lib, rng, hero)

    if action == "lockdown":
        return Group([Marker(np.array([0.0, 6.0, 10.0]))], 0), 1.5

    if action == "watch":
        home = np.array(HOME_POS)
        m_pos = home + np.array([0.0, 0.0, 34.0])
        monster = giant(m_pos, heading=math.pi, anim="idle")
        window = Marker(home + np.array([0.0, 3.5, 4.5]))
        return Group([monster, window], 1, look=monster), 1.0

    if action == "rampage":
        speed = 5.5
        start = road_point - road_dir * (speed * duration / 2 + 40)
        monster = giant(start, path=LinePath(start, road_dir, speed))
        monster.stride = 1.9
        members: list[Actor] = []
        crowd_start = start + road_dir * 48
        hero_fig = Figure(hero, crowd_start + np.array([0.0, 0.0, 1.5]), anim="run",
                          path=LinePath(crowd_start + np.array([0.0, 0.0, 1.5]), road_dir, speed * 1.08))
        members.append(hero_fig)
        side = np.array([road_dir[2], 0.0, -road_dir[0]])
        for i in range(10):
            p = crowd_start + road_dir * rng.uniform(-4, 14) + side * rng.uniform(-4, 4)
            members.append(Figure(_npc(lib, rng), p, anim="run", phase=float(rng.uniform(0, 3)),
                                  path=LinePath(p, road_dir, speed * float(rng.uniform(1.0, 1.2)))))
        members.append(monster)
        return Group(members, 0, look=monster), 1.0

    if action == "street_panic":
        members = [Figure(hero, stage.copy(), anim="panic", face_target=stage + away * 100)]
        for i in range(14):
            ang = rng.uniform(0, 2 * math.pi)
            d = np.array([math.sin(ang), 0.0, math.cos(ang)])
            p = stage + d * rng.uniform(2, 8)
            members.append(Figure(_npc(lib, rng), p, anim="panic", phase=float(rng.uniform(0, 3)),
                                  path=LinePath(p, d, float(rng.uniform(2.5, 4.5)))))
        m_pos = stage + away * 110
        monster = giant(m_pos, path=LinePath(m_pos, toward_cam, 4.0))
        members.append(monster)
        return Group(members, 0, look=monster), 0.9

    # at the narrator's home the threat always comes from the street in front of the door (+z)
    threat = np.array([0.0, 0.0, 1.0]) if setting_name == "home" else away

    if action == "hide":
        hero_pos = stage.copy()
        sister = Figure(lib.figure("sister"), hero_pos + np.array([1.1, 0.0, 0.4]), anim="crouch", size=0.72,
                        face_target=hero_pos + threat * 50 + np.array([1.1, 0, 0.4]), phase=1.3)
        hero_fig = Figure(hero, hero_pos, anim="crouch", face_target=hero_pos + threat * 50)
        side = np.array([threat[2], 0.0, -threat[0]])
        m_start = stage + threat * 70 - side * 40
        monster = giant(m_start, path=LinePath(m_start, side, 3.5))
        return Group([hero_fig, sister, monster], 0, look=monster), 0.45

    if action == "faceoff":
        hero_pos = stage.copy()
        m_pos = hero_pos + threat * 36
        hero_fig = Figure(hero, hero_pos, heading=face(hero_pos, m_pos), anim="idle" if mood != "storm" else "panic")
        monster = giant(m_pos, heading=face(m_pos, hero_pos), anim="lean")
        return Group([hero_fig, monster], 0, look=monster), 1.2

    if action == "push":
        speed = 2.4
        start = road_point - road_dir * speed * duration / 2
        bus = Vehicle(lib.school_bus(), LinePath(start, road_dir, speed), bounce=0.02)
        side = np.array([road_dir[2], 0.0, -road_dir[0]]) * np.sign(np.dot(np.array([road_dir[2], 0, -road_dir[0]]), toward_cam) or 1)
        monster = giant(None, anim="push", path=LinePath(start - road_dir * 25.0, road_dir, speed))
        hero_fig = Figure(hero, start + side * 4.5, anim="walk", path=LinePath(start + side * 4.5 + road_dir * 3, road_dir, speed))
        return Group([bus, monster, hero_fig, Midpoint(bus, monster, 0.4, 9.0)], 3), 1.8

    if action == "friends":
        group, _ = build_actor("celebrate", setting_name, duration, yaw, mood, lib, rng, ground)
        m_pos = stage + away * 32
        group.members.append(giant(m_pos, heading=face(m_pos, stage), anim="wave"))
        group.members.append(Marker(stage + np.array([0.0, 9.0, 0.0])))
        group.focus_index = len(group.members) - 1
        return group, 1.6

    # landscape
    return Group([Marker(stage + np.array([0.0, 2.0, 0.0]))], 0), 1.6


SKYLINE_ACTIONS = {"slum_life", "look_up", "lift_ride", "gate_guards", "climb", "climb_high", "sky_view",
                   "rich_party", "guards_chase", "mirrors", "edge_look"}


def _skyline_scene(action, setting_name, stage, duration, yaw, mood, lib, rng, hero):
    sw = skyline.world
    toward_cam = np.array([math.sin(yaw), 0.0, math.cos(yaw)])

    def deck_point(p, height=skyline.TOP + 4.0):
        """A point on the sky deck to look up at: its edge, or (under the deck) its underside further away."""
        local = p - skyline.CITY
        x = float(np.clip(local[0], -skyline.DECK, skyline.DECK))
        z = float(np.clip(local[2], -skyline.DECK, skyline.DECK))
        target = sw((x, height, z))
        if np.hypot(target[0] - p[0], target[2] - p[2]) < 8.0:  # we are under the deck
            target = p - toward_cam * 30.0
            target[1] = skyline.TOP - 7.0
        return target

    def crowd(kind, n, center, radius, anims, speed=(0.0, 0.0)):
        out = []
        for i in range(n):
            ang = rng.uniform(0, 2 * math.pi)
            p = center + np.array([math.sin(ang), 0.0, math.cos(ang)]) * rng.uniform(2.5, radius)
            anim = str(rng.choice(anims))
            path = None
            if speed[1] > 0:
                d_ang = rng.uniform(0, 2 * math.pi)
                path = LinePath(p, np.array([math.sin(d_ang), 0.0, math.cos(d_ang)]), float(rng.uniform(*speed)))
            out.append(Figure(lib.figure(f"{kind}{int(rng.integers(8))}"), p, anim=anim, phase=float(rng.uniform(0, 4)),
                              path=path, face_target=None if path else center))
        return out

    if action == "slum_life":
        members = [Figure(hero, stage.copy(), anim="look_up", heading=yaw)]
        members += crowd("poor", 12, stage, 12.0, ["walk"], speed=(0.8, 1.4))
        members += crowd("poor", 5, stage, 7.0, ["talk", "idle", "sad"])
        return Group(members, 0, look=Marker(deck_point(stage)), look_ratio=0.12), 0.5

    if action == "look_up":
        target = deck_point(stage, skyline.TOP + 12.0)
        d = target - stage
        hero_fig = Figure(hero, stage.copy(), anim="look_up", heading=math.atan2(d[0], d[2]))
        return Group([hero_fig, Marker(target)], 0, look=Marker(target), look_ratio=0.22), 0.6

    if action in ("lift_ride", "gate_guards"):
        base = sw(skyline.LIFT_POS)
        guards = [Figure(lib.figure(f"guard{i}"), base + np.array([-9.0, 0.0, s_ * 4.0]), anim="idle",
                         face_target=base + np.array([-30.0, 0.0, 0.0])) for i, s_ in enumerate((-1, 1))]
        if action == "lift_ride":
            cabin_key = lib.raw("lift_cabin", skyline.lift_cabin_mesh())
            speed = (skyline.TOP - 0.2) / max(duration * 0.85, 1.0)
            cabin = Vehicle(cabin_key, LinePath(base.copy(), np.array([0.0, 1.0, 0.0]), speed), bounce=0.0)
            rich = Figure(lib.figure("rich1"), base + np.array([0.0, 0.4, 0.0]), anim="idle", heading=-math.pi / 2,
                          path=LinePath(base + np.array([0.0, 0.4, 0.0]), np.array([0.0, 1.0, 0.0]), speed))
            hero_fig = Figure(hero, stage.copy(), anim="look_up", face_target=base)
            return Group([cabin, rich, hero_fig] + guards, 2, look=cabin), 0.8
        hero_start = stage + np.array([-8.0, 0.0, 0.0])
        hero_fig = Figure(hero, hero_start, anim="walk",
                          path=LinePath(hero_start, np.array([1.0, 0.0, 0.0]), 1.4, stop_at=5.0))
        guards[0].anim = "point"
        guards[0].face_target = None
        guards[0].heading = -math.pi / 2
        return Group([hero_fig] + guards, 0, look=guards[0]), 0.5

    if action in ("climb", "climb_high"):
        x = skyline.LADDER_X + 0.45
        y0 = 0.2 if action == "climb" else 34.0
        speed = 0.9 if action == "climb" else 1.0
        start = sw((x, y0, 0.0))
        hero_fig = Figure(hero, start, anim="climb", heading=-math.pi / 2,
                          path=LinePath(start, np.array([0.0, 1.0, 0.0]), speed))
        return Group([hero_fig], 0), 0.45 if action == "climb" else 0.6

    if action == "sky_view":
        palace = sw((0.0, skyline.TOP + 28.0, 0.0))
        hero_fig = Figure(hero, stage.copy(), anim="look_up", face_target=palace)
        rich = crowd("rich", 6, stage + np.array([-18.0, 0.0, 6.0]), 8.0, ["walk"], speed=(0.6, 1.0))
        return Group([hero_fig] + rich, 0, look=Marker(palace)), 0.8

    if action == "rich_party":
        members = [Figure(hero, stage + toward_cam * 7.0, anim="crouch", face_target=stage)]
        members += crowd("rich", 12, stage, 7.0, ["cheer", "talk", "idle", "talk"])
        return Group(members, 0, look=Marker(stage + np.array([0.0, 1.6, 0.0]))), 0.6

    if action == "guards_chase":
        d = np.array([math.sin(yaw + math.pi / 2), 0.0, math.cos(yaw + math.pi / 2)])
        start = stage - d * 4.5 * duration / 2
        members: list[Actor] = [Figure(hero, start, anim="run", path=LinePath(start, d, 4.8))]
        for i in range(3):
            p = start - d * (7 + 3 * i) + np.array([d[2], 0.0, -d[0]]) * rng.uniform(-2, 2)
            members.append(Figure(lib.figure(f"guard{i}"), p, anim="run", phase=float(rng.uniform(0, 2)),
                                  path=LinePath(p, d, 4.6)))
        return Group(members, 0), 0.6

    if action == "mirrors":
        field_c = sw((-60.0, skyline.TOP + 1.5, -60.0))
        hero_fig = Figure(hero, stage.copy(), anim="idle", face_target=field_c)
        return Group([hero_fig, Marker(field_c)], 0, look=Marker(field_c)), 0.8

    # edge_look: at the railing, looking down at the lower city
    out_dir = np.array([1.0, 0.0, 0.0])
    edge = sw((skyline.DECK - 1.2, skyline.TOP, 6.0))
    down = edge + out_dir * 90.0
    down[1] = 0.0
    hero_fig = Figure(hero, edge, anim="sad" if mood in ("night", "storm") else "idle", face_target=edge + out_dir * 10)
    return Group([hero_fig, Marker(down)], 0, look=Marker(down)), 0.8


KRAMPUS_ACTIONS = {"krampus_interview", "bells", "krampus_lane", "krampus_pack", "krampus_window", "krampus_chase", "krampus_door",
                   "krampus_leave"}


SCHOOL_ACTIONS = {"class_friend", "class_shock", "class_pair", "class_intro", "class_legend", "class_throw", "class_react", "class_teacher", "class_newkid",
                  "gym_crowd", "gym_shot", "gym_react"}
SCHOOL_TRACKED = {"class_throw", "gym_shot"}  # one continuous camera that follows the ball


def _scale_figures(group: Group, s: float) -> None:
    """Shrink every person in a scene (feet stay on the ground, seated people stay on their seat);
    a ball held in a thrower's hand moves down with the hand."""
    for m in group.members:
        if not isinstance(m, Figure) or not m.parts:
            continue
        old = m.size
        m.size = old * s
        if m.anim == "sit":
            hip = m.position[1] + 0.95 * old
            m.position = m.position.copy()
            m.position[1] = hip - 0.95 * m.size
    throwers = [m for m in group.members if isinstance(m, Figure) and m.throw_at is not None]
    for m in group.members:
        if isinstance(m, Projectile) and throwers:
            feet = throwers[0].position[1]
            p0 = np.asarray(m.p0, dtype=np.float64).copy()
            p0[1] = feet + (p0[1] - feet) * s
            base = throwers[0].position
            p0[0] = base[0] + (p0[0] - base[0]) * s
            p0[2] = base[2] + (p0[2] - base[2]) * s
            m.p0 = p0


def _school_scene(action, duration, lib, rng, hero, scene):
    from . import school as sc
    C, G = sc.classroom, sc.gym
    variant = scene.variant if scene is not None else ""
    legend_parts = lib.figure("legend")
    up = np.array([0.0, 1.0, 0.0])
    seat_y = 0.47 - 0.95 + 0.04

    def seated(parts, x, z, look=0.0, phase=0.0, anim="sit"):
        return Figure(parts, C((x, seat_y if anim == "sit" else 0.0, z + 0.62)), anim=anim, heading=math.pi,
                      look_turn=look, phase=phase)

    def seg_dist(px, pz, a, b):
        ax, az, bx, bz = a[0], a[1], b[0], b[1]
        vx, vz = bx - ax, bz - az
        k = max(0.0, min(1.0, ((px - ax) * vx + (pz - az) * vz) / max(vx * vx + vz * vz, 1e-6)))
        return math.hypot(px - (ax + k * vx), pz - (az + k * vz))

    def classmates(skip, anim="sit", clear=None, near=None):
        """clear: ((x0, z0), (x1, z1)) keep a free line of sight; near: (x, z, r) keep room around someone."""
        out = []
        for zr in sc.DESK_ROWS:
            for xc in sc.DESK_COLS:
                if (xc, zr) in skip or rng.random() < 0.3:
                    continue
                if clear is not None and seg_dist(xc, zr + 0.62, *clear) < 1.5:
                    continue
                if near is not None and math.hypot(xc - near[0], zr + 0.62 - near[1]) < near[2]:
                    continue
                if anim == "sit":
                    out.append(seated(_npc(lib, rng), xc, zr, look=float(rng.uniform(-0.3, 0.3)),
                                      phase=float(rng.uniform(0, 5))))
                else:  # standing next to the desk, cheering
                    out.append(Figure(_npc(lib, rng), C((xc + 0.65, 0.0, zr + 0.6)), anim="cheer",
                                      heading=math.pi + float(rng.uniform(-0.6, 0.6)), phase=float(rng.uniform(0, 3))))
        return out

    hero_seat = (sc.BACK_SEAT[0], sc.DESK_ROWS[-1])
    legend_seat = (sc.LEGEND_SEAT[0], sc.DESK_ROWS[-1])
    partner = scene.partner if scene is not None else ""
    if action in ("class_friend", "class_shock", "class_pair"):
        # the best friend sits at the desk right next to the narrator
        friend_seat = (0.0, sc.DESK_ROWS[-1])
        # both at the narrator's desk, shoulder to shoulder (so a 9:16 frame can hold them together)
        hero_fig = seated(hero, hero_seat[0] - 0.42, hero_seat[1], look=0.45 if action == "class_shock" else 0.0)
        friend = seated(lib.figure(partner or "max"), hero_seat[0] + 0.42, hero_seat[1],
                        look=-0.35 if action != "class_friend" else 0.1, phase=1.3)
        say = (scene.say if scene is not None else "") or ""
        if say:
            friend.label, friend.label_style, friend.label_locked = say, "danger", True
        others = classmates({hero_seat, friend_seat, legend_seat}, near=(hero_seat[0], sc.DESK_ROWS[-1] + 0.62, 3.2))
        teacher_far = Figure(lib.figure("teacher"), C((0.6, 0.0, -5.4)), anim="talk", heading=0.0, phase=0.5)
        main = hero_fig if action == "class_shock" else friend
        rest = [friend, hero_fig] if action == "class_shock" else [hero_fig]
        return Group([main] + rest + [teacher_far] + others, 0), 0.5
    teacher = Figure(lib.figure("teacher"), C((0.6, 0.0, -5.4)), anim="talk", heading=0.0, phase=0.5)
    if action == "class_intro":
        members = [seated(hero, *hero_seat, look=0.3), teacher] + classmates({hero_seat, legend_seat})
        if variant == "with_legend":
            members.append(seated(legend_parts, *legend_seat, look=-0.2))
        return Group(members, 0), 0.5
    if action == "class_newkid":  # the new kid walks down the aisle to the empty seat in the last row
        start = C((1.5, 0.0, -4.5))
        legend = Figure(legend_parts, start, anim="walk", path=LinePath(start, np.array([0.0, 0.0, 1.0]), 1.4,
                                                                        stop_at=9.0))
        members = [legend, seated(hero, *hero_seat, look=0.5)] + classmates(
            {hero_seat, legend_seat}, clear=((1.5, -4.5), (1.5, 6.5)))
        return Group(members, 0), 0.5
    if action == "class_teacher":
        teacher = Figure(lib.figure("teacher"), C((0.6, 0.0, -5.4)), anim="point", heading=0.0, phase=0.2)
        members = [teacher, seated(hero, *hero_seat), seated(legend_parts, *legend_seat)] + \
            classmates({hero_seat, legend_seat})
        return Group(members, 0), 0.5
    if action == "class_react":
        members = [Figure(hero, C((hero_seat[0] + 0.65, 0.0, hero_seat[1] + 0.6)), anim="cheer", heading=math.pi)]
        members.append(seated(legend_parts, *legend_seat, look=0.0))
        members += classmates({hero_seat, legend_seat}, anim="cheer")
        members.append(Figure(lib.figure("teacher"), C((0.6, 0.0, -5.4)), anim="panic", heading=0.0))
        return Group(members, 0), 0.5
    if action in ("class_legend", "class_throw"):
        thrower_is_legend = variant.startswith("legend")
        src = sc.LEGEND_SEAT if thrower_is_legend else sc.BACK_SEAT
        line = ((src[0], src[2] + 0.62), (sc.TRASH[0], sc.TRASH[2]))
        if variant == "hero_miss":
            line = ((src[0], src[2] + 0.62), (2.5, -sc.CZ))
        members = [seated(hero, *hero_seat, look=0.0), teacher] + classmates(
            {hero_seat, legend_seat}, clear=line, near=(src[0], src[2] + 0.62, 3.6))
        if variant.startswith("legend") or variant == "with_legend":
            members.append(seated(legend_parts, *legend_seat))
        if action == "class_legend":
            members.insert(0, Marker(C(sc.TRASH + np.array([0.0, 0.6, 0.0]))))
            return Group(members, 0), 0.5
        # the thrower stands in the aisle next to their desk
        sx, sz = legend_seat if thrower_is_legend else hero_seat
        stand = C((sx + 1.5 * (-1 if thrower_is_legend else 1), 0.0, sz + 0.9))
        trash = C(sc.TRASH)
        rel = trash - stand
        heading = math.atan2(rel[0], rel[2])
        if variant == "legend_hit":  # over the shoulder: he looks at the window, not at the trash can
            heading = math.pi / 2
        t_rel = duration * 0.42
        thrower = Figure(legend_parts if thrower_is_legend else hero, stand, anim="throw", heading=heading,
                         throw_at=t_rel)
        fw = np.array([math.sin(heading), 0.0, math.cos(heading)])
        side = np.array([fw[2], 0.0, -fw[0]])
        hand = stand + up * 2.35 + fw * 0.15 - side * 0.65
        flight = 1.5
        if variant == "hero_miss":  # way off: hits the wall above the board and drops to the floor
            target = C((-5.0, 3.5, -sc.CZ + 0.25))  # the wall clock
            ball = Projectile(lib.raw("paper_ball", sc.paper_ball_mesh()), hand, target, t_rel, t_rel + flight,
                              height=0.6, end="miss", radius=0.075)
        else:
            target = trash + up * (sc.TRASH_TOP + 0.05)
            ball = Projectile(lib.raw("paper_ball", sc.paper_ball_mesh()), hand, target, t_rel, t_rel + flight,
                              height=1.1, end="in", floor=0.25, radius=0.075)
        if thrower_is_legend:
            members = [m for m in members if not (isinstance(m, Figure) and m.parts == legend_parts)]
        else:
            members = [m for m in members if not (isinstance(m, Figure) and m.parts == hero)]
        return Group([thrower, ball] + members, 0), 0.5
    # ---------------- gym
    def bleachers(n_rows=6, anim="sit"):
        out = []
        for r in range(n_rows):
            z = -sc.GZ + 0.5 + r * 0.8 + 0.35
            top = 0.45 + r * 0.45 + 0.06
            for x in np.arange(-sc.GX + 3.6, sc.GX - 3.0, 1.15):
                if rng.random() < 0.18:
                    continue
                xx = float(x + rng.uniform(-0.15, 0.15))
                if anim == "sit":
                    out.append(Figure(_npc(lib, rng), G((xx, top - 0.95 + 0.47, z)), anim="sit", heading=0.0,
                                      look_turn=float(rng.uniform(-0.3, 0.3)), phase=float(rng.uniform(0, 5))))
                else:
                    out.append(Figure(_npc(lib, rng), G((xx, top, z)), anim="cheer", heading=0.0,
                                      phase=float(rng.uniform(0, 3))))
        return out

    principal = Figure(lib.figure("principal"), G((-1.5, 0.0, 1.2)), anim="talk", heading=math.pi * 0.9, phase=0.3)
    if action == "gym_crowd":
        members = [principal, Figure(legend_parts, G((0.6, 0.0, 1.6)), anim="idle", heading=math.pi),
                   Figure(hero, G((1.6, 0.0, 2.2)), anim="idle", heading=math.pi * 0.9)] + bleachers()
        return Group(members, 0), 0.5
    if action == "gym_react":
        members = [Figure(legend_parts, G((sc.GX - 6.0, 0.0, 0.5)), anim="idle", heading=-math.pi / 2),
                   Figure(hero, G((sc.GX - 6.0, 0.0, -1.0)), anim="cheer", heading=-math.pi / 2)]
        for k in range(16):  # students storming the court
            start = G((float(rng.uniform(-8, 4)), 0.0, float(rng.uniform(-5.5, -3.5))))
            d = G((sc.GX - 6.0, 0.0, 0.0)) - start
            d[1] = 0.0
            d /= np.linalg.norm(d)
            members.append(Figure(_npc(lib, rng), start, anim="run", phase=float(rng.uniform(0, 3)),
                                  path=LinePath(start, d, float(rng.uniform(3.0, 4.5)), stop_at=float(np.linalg.norm(
                                      G((sc.GX - 6.0, 0.0, 0.0)) - start)) - 1.5 - k * 0.1)))
        members += bleachers(anim="cheer")
        return Group(members, 0), 0.5
    # gym_shot: a half-court shot at the +x hoop
    shooter_parts = hero if variant == "hero_open" else legend_parts
    stand = G((0.0, 0.0, 0.0))
    t_rel = duration * (0.55 if variant == "hero_open" else 0.4)
    shooter = Figure(shooter_parts, stand, anim="shoot", heading=math.pi / 2, throw_at=t_rel)
    rim = G(sc.HOOP)
    hand = stand + up * 2.55 + np.array([0.25, 0.0, 0.0])
    flight = 1.9
    end = "in"
    if variant == "hero_open":  # cliffhanger: the video ends while the ball is still in the air
        flight = duration * 0.9
    ball = Projectile(lib.raw("basketball", sc.basketball_mesh()), hand, rim + up * 0.15, t_rel, t_rel + flight,
                      height=4.2, end=end, radius=0.13)
    members = [shooter, ball] + bleachers()
    if variant == "hero_open":
        members.append(Figure(legend_parts, G((-0.6, 0.0, -1.8)), anim="idle", heading=math.pi / 2))
    return Group(members, 0), 0.5


WILD_ACTIONS = {"cabin_stairs", "cabin_hide", "wild_stairs", "wild_hide", "wild_arrive", "wild_porch", "wild_tower", "wild_forest", "wild_thing", "cabin_note", "cabin_radio",
                "cabin_window", "cabin_door", "cabin_bunk"}
CABIN_ACTIONS = {a for a in WILD_ACTIONS if a.startswith("cabin_")}


def _wild_scene(action, duration, lib, rng, hero, scene):
    """Ranger station in the wilderness. scene.variant == "thing": the tall thing shows up in this scene."""
    from . import wild as wd
    W, R = wd.world, wd.room
    say = (scene.say if scene is not None else "") or ""
    thing_on = scene is not None and scene.variant == "thing"
    tp = lib.figure("tall_thing")

    def thing(pos, face, anim="doll"):
        return Figure(tp, np.asarray(pos, dtype=np.float64), anim=anim, face_target=np.asarray(face, dtype=np.float64),
                      size=1.55, phase=1.3)

    def voice(pos):  # an invisible speaker (e.g. the radio) that can carry a speech bubble
        f = Figure({}, np.asarray(pos, dtype=np.float64) - np.array([0.0, 1.6, 0.0]))
        if say:
            f.label, f.label_style, f.label_locked = say, "danger", True
        return f

    if action == "wild_arrive":  # walking up the dirt road towards the station, backpack on
        start = W((0.0, 0.0, -30.0))
        hero_fig = Figure(hero, start, anim="walk", path=LinePath(start, np.array([0.0, 0.0, 1.0]), 1.4))
        return Group([hero_fig, Marker(W((0.0, 3.0, 12.0)))], 0, look=None), 0.5
    if action == "wild_porch":
        p = W(wd.PORCH_LOCAL + np.array([0.8, -0.35, 0.0]))
        hero_fig = Figure(hero, p + np.array([0.0, 0.42, 0.0]), anim="idle", face_target=W((0.0, 0.0, -30.0)))
        members = [hero_fig]
        if thing_on:
            members.append(thing(W((-6.0, 0.0, -31.0)), p))
        return Group(members, 0), 0.5
    if action == "wild_tower":
        top = W(wd.TOWER_LOCAL + np.array([0.0, wd.TOWER_TOP + 0.25, -1.2]))
        hero_fig = Figure(hero, top, anim="look_up" if not thing_on else "idle", face_target=top + np.array([0.0, 0.0, -10.0]))
        members = [hero_fig]
        if thing_on:
            members.append(thing(W((-10.0, 0.0, -20.0)), top, anim="doll"))
        return Group(members, 0), 0.6
    if action == "wild_stairs":  # climbing the tower stairs (second flight), counting every step
        tx, _, tz = wd.TOWER_LOCAL
        half, flight = 2.4, wd.TOWER_TOP / 5
        z0, z1 = tz + half - 0.3, tz - half + 0.3
        start = W((tx + half + 0.7, flight + flight / 8, z0))
        d = np.array([0.0, flight * 7 / 8, z1 - z0])
        length = float(np.linalg.norm(d))
        d /= length
        speed = length / max(duration, 1.0) * 0.8
        hero_fig = Figure(hero, start, anim="walk", path=LinePath(start, d, speed), heading=math.pi)
        members = [hero_fig]
        if thing_on:  # something is waiting on the landing above
            members.append(thing(W((tx + half + 0.7, 2 * flight + 0.1, z1 - 0.2)), start, anim="doll"))
        return Group(members, 0), 0.5
    if action == "wild_hide":  # crouched behind the woodpile while it walks across the clearing
        c = wd.CABIN_LOCAL
        hp = W((c[0] + wd.CABIN_W / 2 + 2.4, 0.0, c[2] - 1.0))
        hero_fig = Figure(hero, hp, anim="crouch", face_target=hp + np.array([-10.0, 0.0, 0.0]))
        members = [hero_fig]
        if thing_on:
            tp0 = W((-1.0, 0.0, 2.6))
            tdir = np.array([1.0, 0.0, 0.0])
            members.append(thing(tp0, hp, anim="walk"))
            members[-1].path = LinePath(tp0, tdir, 1.2)
        return Group(members, 0), 0.5
    if action == "wild_forest":  # on the trail with a flashlight; something keeps pace between the trees
        d = wd.TRAIL_DIR
        start = W(d * 22.0)
        hero_fig = Figure(hero, start, anim="walk", path=LinePath(start, d, 1.1))
        members = [hero_fig]
        if thing_on:
            side = np.array([d[2], 0.0, -d[0]])
            tpos = start - d * 9.0 + side * 6.5
            members.append(thing(tpos, start, anim="walk"))
            members[-1].path = LinePath(tpos, d, 1.1)
        return Group(members, 0), 0.5
    if action == "wild_thing":  # it stands at the edge of the clearing, staring at the lit cabin
        cabin = W(wd.CABIN_LOCAL)
        tpos = W((4.0, 0.0, -24.0))
        return Group([thing(tpos, cabin), Marker(cabin + np.array([0.0, 2.0, 0.0]))], 0), 0.6
    # ------- inside the station
    variant = scene.variant if scene is not None else ""
    deco = [Prop(lib.raw("wild_door_gap", wd.door_gap_mesh(), material=3), R(wd.DOOR_LOCAL + np.array([0.0, 0.02, 0.09])))]
    if variant == "feet":  # someone is standing right outside the door (you only see the shadow)
        deco.append(Prop(lib.raw("wild_door_feet", wd.door_feet_mesh()), R(wd.DOOR_LOCAL + np.array([0.0, 0.02, 0.105])),
                         visible=lambda t: t > 0.8))
    if variant == "eyes" and action == "cabin_stairs":  # two glints in the black attic hatch
        deco.append(Prop(lib.raw("wild_eyes", wd.eyes_mesh(), material=3), R(wd.HATCH_LOCAL + np.array([0.0, -0.08, 0.0])),
                         visible=lambda t: t > 1.2 and (t % 3.1) > 0.15))
    if variant == "eyes" and action == "cabin_window":  # far out in the dark, between the trees
        deco.append(Prop(lib.raw("wild_eyes", wd.eyes_mesh(), material=3), R(wd.WINDOW_LOCAL + np.array([0.3, 0.1, 4.5])),
                         visible=lambda t: (t % 2.7) > 0.12))
    deco += [Prop(lib.raw("wild_lantern", wd.lantern_mesh(), material=3), R(wd.LANTERN_LOCAL)),
            Prop(lib.raw("wild_radio_glow", wd.radio_glow_mesh(), material=3),
                 R(wd.RADIO_LOCAL + np.array([0.26, 0.12, 0.0])), visible=lambda t: math.sin(t * 6.0) > -0.2)]
    if action == "cabin_stairs":  # climbing the attic stairs, counting every step
        run = (wd.STAIR_X1 - wd.STAIR_X0) / wd.STAIR_STEPS
        rise = wd.RH / wd.STAIR_STEPS
        zmid = (wd.STAIR_Z0 + wd.STAIR_Z1) / 2
        start = R((wd.STAIR_X0 - 0.6, 0.0, zmid))
        d = np.array([run, rise, 0.0])
        d /= np.linalg.norm(d)
        steps = 5 if variant != "eyes" else 6
        length = steps * float(np.hypot(run, rise))
        speed = length / max(duration * 0.85, 1.0)
        start = start + np.array([0.6, 0.0, 0.0])
        hero_fig = Figure(hero, start, anim="walk", path=LinePath(start, d, speed))
        if variant == "eyes":  # frozen on the eleventh step, looking up
            hero_fig = Figure(hero, start + d * float(np.hypot(run, rise)) * 1.0, anim="look_up",
                              face_target=R(wd.HATCH_LOCAL))
        return Group([hero_fig, Marker(R(wd.HATCH_LOCAL))] + deco, 0), 0.4
    if action == "cabin_hide":  # under the high bunk, staring at the light under the door
        # first person: we ARE under the bed, so no body is drawn
        return Group([Marker(R(wd.DOOR_LOCAL + np.array([0.0, 0.3, 0.0])))] + deco, 0), 0.4
    if action == "cabin_note":
        p = R(wd.NOTE_LOCAL + np.array([0.75, -wd.NOTE_LOCAL[1], 1.0]))
        hero_fig = Figure(hero, p, anim="idle", face_target=R(wd.NOTE_LOCAL))
        return Group([hero_fig, Marker(R(wd.NOTE_LOCAL))] + deco, 0), 0.4
    if action == "cabin_radio":
        p = R(wd.DESK_LOCAL + np.array([0.95, 0.0, 0.0]))
        hero_fig = Figure(hero, p, anim="talk" if scene is not None and scene.speaker else "idle",
                          face_target=R(wd.RADIO_LOCAL))
        return Group([hero_fig, voice(R(wd.RADIO_LOCAL + np.array([0.1, 0.5, 0.0])))] + deco, 0), 0.4
    if action == "cabin_window":
        p = R(wd.WINDOW_LOCAL + np.array([-1.0, -wd.WINDOW_LOCAL[1], -0.9]))
        hero_fig = Figure(hero, p, anim="idle", face_target=R(wd.WINDOW_LOCAL))
        members = [hero_fig]
        if thing_on:
            members.append(thing(R(wd.WINDOW_LOCAL + np.array([0.2, -wd.WINDOW_LOCAL[1], 3.2])), p, anim="doll"))
        return Group(members + deco, 0), 0.4
    if action == "cabin_door":
        p = R(wd.DOOR_LOCAL + np.array([-0.2, 0.0, 2.2]))
        hero_fig = Figure(hero, p, anim="idle", face_target=R(wd.DOOR_LOCAL))
        return Group([hero_fig, voice(R(wd.DOOR_LOCAL + np.array([0.0, 2.0, 0.1])))] + deco, 0), 0.4
    # cabin_bunk: lying awake in the bunk
    p = R(wd.BUNK_LOCAL + np.array([0.0, 0.85, 0.2]))
    hero_fig = Figure(hero, p, anim="lie", heading=math.pi)
    return Group([hero_fig] + deco, 0), 0.4


def _city_life(focus, duration, lib, rng):
    """Background life for every big-city scene: traffic on the far lanes, people on the sidewalks."""
    from . import city as cty
    local_z = focus[2] - cty.CITY[2]
    near = -1.0 if local_z < 2.0 else 1.0  # the side of the avenue the scene happens on
    far = -near
    out: list[Actor] = []
    x0 = focus[0]
    for lane_z, direction in ((far * 2.2, 1.0), (far * 5.0, -1.0)):
        speed = float(rng.uniform(9.0, 12.0))
        dvec = np.array([direction, 0.0, 0.0])
        for k in range(4):
            start = np.array([x0 - direction * (speed * duration / 2 + 25 * k + rng.uniform(0, 8)), 0.0,
                              cty.CITY[2] + lane_z])
            key = lib.bus() if (k == 2 and direction > 0) else lib.car(int(rng.integers(1, 6)))
            out.append(Vehicle(key, LinePath(start, dvec, speed), phase=float(rng.uniform(0, 5))))
    for k in range(9):  # pedestrians walking along both sidewalks
        on_near = k < 3
        zz = cty.CITY[2] + (near if on_near else far) * (cty.AVENUE_HALF + rng.uniform(1.2, 3.8))
        if on_near and abs(zz - focus[2]) < 3.0:
            zz += near * 2.5
        direction = 1.0 if rng.random() < 0.5 else -1.0
        start = np.array([x0 + rng.uniform(-30, 30), 0.0, zz])
        out.append(Figure(_npc(lib, rng), start, anim="walk", phase=float(rng.uniform(0, 4)),
                          path=LinePath(start, np.array([direction, 0.0, 0.0]), float(rng.uniform(1.0, 1.6)))))
    return out


CITY_ACTIONS = {"mayor_speech", "zero_pride", "hat_walk", "hat_storm", "zero_panic", "hat_trial", "hat_talk", "hat_gift"}


def _city_scene(action, stage, duration, facing_cam, lib, rng, hero, scene):
    """Zero City: everyone's number is 0, except the man who never takes off his hat."""
    from . import city as cty, props as prp

    def at(ang, r, center=None):
        c = stage if center is None else center
        return c + np.array([math.sin(ang), 0.0, math.cos(ang)]) * r

    number = (scene.reply if scene is not None and scene.reply else "") or "312"
    monument = cty.world(cty.MONUMENT_LOCAL)
    crowd_anims = ("idle", "talk", "point", "idle")

    def crowd(n, center, r0, r1, spread=2.4, anims=crowd_anims, look_at=None):
        out = []
        for i in range(n):
            p = at(facing_cam + math.pi + rng.uniform(-spread, spread), rng.uniform(r0, r1), center)
            out.append(Figure(_npc(lib, rng), p, anim=str(rng.choice(anims)), phase=float(rng.uniform(0, 4)),
                              face_target=center if look_at is None else look_at))
        return out

    hat_man_parts = lib.figure("hat_man")
    if action == "zero_pride":  # proud citizens in front of the giant golden zero
        hero_fig = Figure(hero, stage.copy(), heading=facing_cam, anim="cheer")
        members = [hero_fig] + crowd(16, stage, 3.0, 11.0, anims=("cheer", "point", "idle", "cheer"), look_at=monument)
        return Group(members, 0, look=Marker(monument + np.array([0.0, 10.0, 0.0])), look_ratio=0.45), 0.55
    if action == "hat_walk":  # the man with the hat walks down the sidewalk, everyone stares
        d = np.array([math.sin(facing_cam + math.pi / 2), 0.0, math.cos(facing_cam + math.pi / 2)])
        start = stage - d * 6.0
        man = Figure(hat_man_parts, start, anim="walk", path=LinePath(start, d, 1.2), label_locked=True)
        hero_fig = Figure(hero, at(facing_cam, 2.5) + d * 2.0, anim="idle", face_target=stage)
        members = [man, hero_fig] + crowd(10, stage, 3.5, 9.0, look_at=stage)
        return Group(members, 0, look=man, look_ratio=0.5), 0.5
    if action == "hat_storm":  # the wind blows his hat off: his number appears
        off = duration * 0.38
        man = Figure(hat_man_parts, stage.copy(), heading=facing_cam, anim="idle", label_locked=True,
                     hat_off_at=off, label_at=off + 0.15, label_late=number, label_style="danger")
        hero_fig = Figure(hero, at(facing_cam + 0.9, 4.0), anim="idle", face_target=stage)
        members = [man, hero_fig] + crowd(12, stage, 4.0, 10.0, anims=("idle", "point", "idle"), look_at=stage)
        return Group(members, 0), 0.45
    if action == "zero_panic":  # everybody runs away from the man with the number
        man = Figure(lib.figure("hat_man"), stage.copy(), heading=facing_cam, anim="sad", label_locked=True,
                     label=number, label_style="danger", hat_off_at=-10.0)
        hero_fig = Figure(hero, at(facing_cam + 0.7, 5.0), anim="idle", face_target=stage)
        members: list[Actor] = [man, hero_fig]
        for i in range(16):
            ang = rng.uniform(0, 2 * math.pi)
            dirv = np.array([math.sin(ang), 0.0, math.cos(ang)])
            p = stage + dirv * rng.uniform(2.5, 6.0)
            members.append(Figure(_npc(lib, rng), p, anim="panic", phase=float(rng.uniform(0, 3)),
                                  path=LinePath(p, dirv, float(rng.uniform(3.0, 4.5)))))
        return Group(members, 0), 0.6
    if action == "hat_trial":  # the city surrounds him in front of the monument
        center = stage + (monument - stage) * 0.45
        center[1] = stage[1]
        man = Figure(hat_man_parts, center, heading=facing_cam, anim="sad", label_locked=True, label=number,
                     label_style="danger", hat_off_at=-10.0)
        hero_fig = Figure(hero, at(facing_cam + 1.0, 4.5, center), anim="idle", face_target=center)
        ring = []
        for i in range(18):
            ang = facing_cam + math.pi * 0.35 + i / 18 * math.pi * 1.3
            p = at(ang, rng.uniform(6.0, 8.5), center)
            ring.append(Figure(_npc(lib, rng), p, anim=str(rng.choice(("point", "idle", "point"))),
                               phase=float(rng.uniform(0, 3)), face_target=center))
        return Group([man, hero_fig] + ring, 0, look=man, look_ratio=0.55), 0.55
    if action == "mayor_speech":  # the mayor on the plinth of the golden zero, the crowd below
        podium = monument + (stage - monument) * 0.6
        podium[1] = stage[1]
        speaker_parts = lib.figure(scene.partner) if scene is not None and scene.partner else lib.figure("mayor")
        mayor = Figure(speaker_parts, podium, heading=facing_cam, anim="talk", label_locked=True,
                       label=number, label_style="danger")
        hero_fig = Figure(hero, at(facing_cam + 0.5, 5.5, podium), anim="idle", face_target=podium)
        members = [mayor, hero_fig] + crowd(16, podium, 4.0, 10.0, spread=1.2, anims=("idle", "cheer", "idle"),
                                            look_at=podium)
        return Group(members, 0, look=mayor, look_ratio=0.6), 0.5
    if action == "hat_talk":  # face to face with him
        friend_pos = at(facing_cam + 1.4, 2.6)
        hero_fig = Figure(hero, stage.copy(), anim="idle", face_target=friend_pos)
        man = Figure(hat_man_parts, friend_pos, anim="talk", face_target=stage, label_locked=True, label=number,
                     label_style="danger", hat_off_at=-10.0)
        return Group([hero_fig, man], 0, look=man, look_ratio=0.5), 0.4
    # hat_gift: his hat lies on our doorstep
    door = cty.world((cty.HOME_LOCAL[0], 0.0, -(cty.AVENUE_HALF + cty.WALK) + 0.4))
    hat_key = lib.raw("hat_prop", prp.hat_builder().build())
    hat = Prop(hat_key, door + np.array([0.0, -0.78, 0.9]), heading=0.4)
    hero_fig = Figure(hero, door + np.array([-1.9, 0.0, 2.2]), anim="sad", face_target=door + np.array([0.0, 0.0, 0.9]))
    return Group([hero_fig, hat, Marker(door + np.array([0.0, 0.3, 0.9]))], 0, look=hat, look_ratio=0.5), 0.3


def _krampus_scene(action, stage, duration, yaw, mood, lib, rng, hero, scene):
    kp = lib.figure("krampus")
    toward = np.array([math.sin(yaw), 0.0, math.cos(yaw)])
    away = -toward
    side = np.array([toward[2], 0.0, -toward[0]])

    def krampus(pos, **kw):
        kw.setdefault("phase", float(rng.uniform(0, 3)))
        return Figure(kp, np.asarray(pos, dtype=np.float64), size=1.25, **kw)

    if action == "bells":  # bells in the distance: everyone hurries home
        members: list[Actor] = [Figure(hero, stage.copy(), anim="run", path=LinePath(stage.copy(), toward, 3.8))]
        for i in range(7):
            p = stage + side * rng.uniform(-6, 6) + away * rng.uniform(0, 8)
            d = toward + side * rng.uniform(-0.6, 0.6)
            members.append(Figure(_npc(lib, rng), p, anim="run", phase=float(rng.uniform(0, 3)),
                                   path=LinePath(p, d / np.linalg.norm(d), float(rng.uniform(3.0, 4.2)))))
        for i in range(2):
            p = stage + away * (55 + 8 * i) + side * (i * 4 - 2)
            members.append(krampus(p, anim="stomp", path=LinePath(p, toward, 1.4)))
        return Group(members, 0), 0.6
    if action == "krampus_interview":  # face to face in the lane, the narrator holds out a microphone
        k_pos = stage + side * 1.6
        h_pos = stage - side * 1.6
        k = krampus(k_pos, anim="lurk", face_target=h_pos)
        reporter = Figure(hero, h_pos, anim="talk", face_target=k_pos)
        return Group([reporter, k, Marker((k_pos + h_pos) / 2 + np.array([0.0, 2.0, 0.0]))], 2, look=k,
                     look_ratio=0.5), 0.45
    if action == "krampus_lane":  # Krampus stomps down the lane, the narrator hides behind a woodpile
        start = stage + away * 13.0
        k = krampus(start, anim="stomp", path=LinePath(start, toward, 1.0))
        hide = Figure(hero, stage + side * 3.0 + toward * 2.0, anim="crouch", face_target=start)
        return Group([hide, k], 0, look=k, look_ratio=0.75), 0.45
    if action == "krampus_pack":  # a whole pack of Krampusse circling the square
        members = [Figure(hero, stage + toward * 9.0, anim="crouch", face_target=stage)]
        for i in range(6):
            ang = i / 6 * 2 * math.pi
            p = stage + np.array([math.sin(ang), 0, math.cos(ang)]) * 7.0
            d = np.array([math.cos(ang), 0, -math.sin(ang)])
            members.append(krampus(p, anim="stomp", path=LinePath(p, d, 1.1)))
        members.append(Marker(stage + np.array([0.0, 2.0, 0.0])))
        return Group(members, len(members) - 1), 0.7
    if action == "krampus_window":  # outside the narrator's chalet, staring at the window
        from . import village as vil
        home = vil.world(vil.HOME_LOCAL)
        window = home + np.array([0.0, 4.8, 4.8])
        k = krampus(home + np.array([1.5, 0.0, 9.5]), anim="lurk", face_target=window)
        return Group([k, Marker(window)], 0, look=Marker(window), look_ratio=0.4), 0.5
    if action == "krampus_chase":
        d = side
        start = stage - d * 6.0
        runner = Figure(hero, start, anim="run", path=LinePath(start, d, 4.6))
        k = krampus(start - d * 7.0, anim="stomp", path=LinePath(start - d * 7.0, d, 4.4))
        return Group([runner, k], 0), 0.55
    if action == "krampus_door":  # face to face at the front door
        hero_fig = Figure(hero, stage.copy(), anim="idle", face_target=stage + toward * 4.0)
        k = krampus(stage + toward * 4.2, anim="point", face_target=stage)
        # shot over Krampus' shoulder towards the narrator in the doorway (the house is behind the narrator)
        return Group([k, hero_fig], 0, look=hero_fig, look_ratio=0.7), 0.5
    # krampus_leave: walking away into the forest at dawn
    k = krampus(stage.copy(), anim="stomp", path=LinePath(stage.copy(), away, 1.3))
    watcher = Figure(hero, stage + toward * 10.0, anim="idle", face_target=stage)
    return Group([watcher, k], 0, look=k, look_ratio=0.5), 0.6


LR_ACTIONS = {"lr_goodbye", "lr_couch", "lr_upstairs", "lr_hold", "lr_phone", "lr_door", "lr_two", "lr_knock",
              "lr_twins"}


def _livingroom_scene(action, duration, lib, rng, hero, scene):
    w = livingroom.world
    say = (scene.say if scene is not None else "") or ""
    reply = (scene.reply if scene is not None else "") or ""
    door_key = lib.raw("lr_door", livingroom.door_mesh())
    tv_key = lib.raw("lr_tv", livingroom.tv_mesh(), material=3)
    lamp_key = lib.raw("lr_lamp", livingroom.lamp_mesh(), material=3)
    partner = (scene.partner if scene is not None and scene.partner else "sister")
    sister_parts = lib.figure(partner)
    psize = 0.72 if partner in ("sister", "doll", "finn") else 1.0
    landing = w(livingroom.LANDING_LOCAL)
    parent = (scene.parent if scene is not None and scene.parent else "mom")

    def ramp(a0, a1, t0=0.1, t1=0.6):
        def f(t):
            u = min(max((t / max(duration, 1e-6) - t0) / (t1 - t0), 0.0), 1.0)
            return a0 + (a1 - a0) * u * u * (3 - 2 * u)
        return f

    door_angle = ramp(0.0, 1.35) if action in ("lr_door", "lr_two") else (lambda t: 0.0)
    if action == "lr_two":
        door_angle = lambda t: 1.35  # noqa: E731
    members: list[Actor] = [
        Prop(door_key, w(livingroom.DOOR_HINGE_LOCAL), angle=door_angle),
        Prop(tv_key, w(livingroom.TV_LOCAL), visible=lambda t: (t * 11.0) % 1.0 > 0.12),
        Prop(lamp_key, w(livingroom.LAMP_LOCAL)),
        *([Prop(lib.raw("lr_neon", livingroom.neon_mesh(), material=3), livingroom.ROOM.copy())] if scene is not None and scene.mood.startswith("neon") else []),
    ]
    couch = livingroom.COUCH_LOCAL
    middle = w((-0.6, 0.0, 0.6))
    look: Actor | None = None
    focus = 0

    def fake_mom(label=""):
        stair_thing = (scene.variant if scene is not None and scene.variant else "") or "mom_fake"
        f = Figure(lib.figure(stair_thing), landing.copy(), heading=0.35, anim="doll", phase=1.0, tint=(2.3, 2.3, 2.6))
        if label:
            f.label, f.label_style, f.label_locked = label, "danger", True
        return f

    if action in ("lr_couch", "lr_phone"):
        seat = livingroom.seat_height()

        def on_couch(dz, size):
            p_ = w(couch + np.array([0.0, 0.0, dz]))
            p_[1] = seat - 0.95 * size + 0.05
            return p_

        hero_fig = Figure(hero, on_couch(0.5, 1.0), anim="sit",
                          heading=-math.pi / 2, look_turn=0.0 if action == "lr_couch" else 0.5)
        sis = Figure(sister_parts, on_couch(-0.6, psize),
                     anim="sit", heading=-math.pi / 2, size=psize, look_turn=-0.35)
        members = [hero_fig, sis] + members
        if action == "lr_couch" and say:
            members.append(fake_mom(say))
    elif action == "lr_goodbye":
        mom = Figure(lib.figure(parent), w((-2.7, 0.0, 2.9)), anim="talk", face_target=middle,
                     label=say, label_style="speech_hero", label_locked=True)
        hero_fig = Figure(hero, middle + np.array([0.7, 0.0, -0.2]), anim="idle", face_target=w((-2.7, 0, 2.9)))
        sis = Figure(sister_parts, middle + np.array([1.7, 0.0, 0.2]), anim="idle", size=psize,
                     face_target=w((-2.7, 0, 2.9)))
        members = [hero_fig, sis, mom] + members
        look, focus = mom, 0
    elif action in ("lr_upstairs", "lr_hold"):
        stair = w(livingroom.STAIR_FOOT_LOCAL)
        hero_fig = Figure(hero, middle.copy(), anim="look_up", face_target=landing)
        if action == "lr_hold":  # little sister starts walking to the stairs, the narrator grabs her
            sis_start = middle + np.array([0.6, 0.0, -0.5])
            d = stair - sis_start
            d[1] = 0.0
            d /= np.linalg.norm(d)
            sis = Figure(sister_parts, sis_start, anim="walk", size=psize,
                         path=LinePath(sis_start, d, 0.7, stop_at=1.2))
            hero_fig.anim = "point"
            hero_fig.face_target = stair
        else:
            sis = Figure(sister_parts, middle + np.array([-0.6, 0.0, 0.5]), anim="look_up", size=psize,
                         face_target=landing)
        members = [hero_fig, sis, fake_mom(say)] + members
        look, focus = members[2], 0
    elif action == "lr_twins":  # two identical moms side by side: spot the fake
        left, right = w((-1.2, 0.0, -1.2)), w((0.6, 0.0, -1.2))
        fake_left = False  # same side in every scene, so the puzzle is fair
        real = Figure(lib.figure(parent), right if fake_left else left, anim="idle", heading=0.0, phase=0.7)
        fake = Figure(lib.figure(parent + "_fake"), left if fake_left else right, anim="idle", heading=0.0, phase=1.9,
                      tint=(1.12, 1.1, 1.16))
        members = [real, fake, Marker(w((-0.3, 1.9, -1.2)))]  # just the two of them, nobody in the way
        look, focus = None, 2
    elif action == "lr_knock":  # someone knocks at the closed front door; the kids stare at it
        door = w((-3.0, 0.0, 3.6))
        hero_fig = Figure(hero, middle.copy(), anim="idle", face_target=door)
        sis = Figure(sister_parts, middle + np.array([-0.7, 0.0, -0.4]), anim="idle", size=psize, face_target=door)
        members = [hero_fig, sis, Marker(door + np.array([0.0, 1.3, 0.0]))] + members
        look, focus = members[2], 0
    elif action in ("lr_door", "lr_two"):
        start = w((-3.0, 0.0, 5.2))
        mom = Figure(lib.figure(parent), start, anim="walk", label=say if action == "lr_door" else say,
                     label_style="speech_hero", label_locked=True,
                     path=LinePath(start, np.array([0.0, 0.0, -1.0]), 1.2, stop_at=2.4 if action == "lr_door" else 0.01))
        if action == "lr_two":
            mom.path = None
            mom.position = w((-3.0, 0.0, 2.8))
            mom.anim = "idle"
            mom.face_target = middle
        hero_fig = Figure(hero, middle.copy(), anim="idle", face_target=w((-3.0, 0.0, 2.8)))
        sis = Figure(sister_parts, middle + np.array([-0.5, 0.0, -0.5]), anim="idle", size=psize,
                     face_target=w((-3.0, 0.0, 2.8)))
        members = [hero_fig, sis, mom] + members
        if action == "lr_two":
            members.append(fake_mom(reply))
            look = members[-1]
        else:
            look = mom
    return Group(members, focus, look=look, look_ratio=0.55), 0.3


def _bedroom_scene(action: str, duration: float, lib: ActorLibrary, rng: np.random.Generator, hero):
    w = interior.world
    door_key = lib.raw("door", interior.door_mesh())
    closet_key = lib.raw("closet_door", interior.closet_door_mesh())
    lamp_key = lib.raw("lamp_glow", interior.lamp_glow_mesh(), material=3)
    eyes_key = lib.raw("eyes_glow", interior.eyes_mesh(), material=3)

    def ramp(a0, a1, t0=0.15, t1=0.85):
        def f(t):
            u = min(max((t / max(duration, 1e-6) - t0) / (t1 - t0), 0.0), 1.0)
            return a0 + (a1 - a0) * (u * u * (3 - 2 * u))
        return f

    door_angle = {"noises": ramp(0.0, 0.45), "doorway": ramp(0.55, 1.2, 0.0, 0.5),
                  "empty_doorway": ramp(1.2, 1.35)}.get(action, lambda t: 0.0)
    closet_angle = ramp(0.0, 0.55, 0.1, 0.6) if action == "closet" else (lambda t: 0.0)
    members: list[Actor] = [
        # hinge on the far side so the opening door swings away from the bed's line of sight
        Prop(door_key, w(interior.DOOR_HINGE_LOCAL + np.array([0.0, 0.0, interior.DOOR_WIDTH])), heading=math.pi,
             angle=lambda t: -door_angle(t)),
        Prop(closet_key, w(interior.CLOSET_LOCAL + np.array([-1.0, 0.0, -0.15])), angle=closet_angle),
        Prop(closet_key, w(interior.CLOSET_LOCAL + np.array([1.0, 0.0, -0.15])), heading=math.pi),
        Prop(lamp_key, w(interior.LAMP_LOCAL)),
    ]
    bed = interior.BED_LOCAL
    sitting = action in ("sit_up", "doorway", "empty_doorway", "doll_behind")
    if sitting:
        hero_fig = Figure(hero, w(bed + np.array([0.0, interior.BED_SURFACE - 0.95 * 0.8 + 0.05, -0.55])),
                          anim="sit", size=0.8, look_turn=-0.95)
    else:
        hero_fig = Figure(hero, w(bed + np.array([0.0, interior.BED_SURFACE + 0.2, 1.05])), anim="lie", size=0.8)
    members.insert(0, hero_fig)
    look = None
    if action == "doorway":
        m = Monster(lib.monster(), w(interior.HALLWAY_MONSTER_LOCAL), heading=math.pi / 2, size=0.25,
                    anim="lean", phase=float(rng.uniform(0, 3)))
        members.append(m)
        look = m
    if action in DOLL_SPOTS:
        spot, target = DOLL_SPOTS[action]
        doll = Figure(lib.figure("doll"), w(spot), anim="doll", size=0.21, face_target=w(target))
        members.append(doll)
        look = doll
        if action == "doll_behind":
            # frame the narrator's face with the doll peeking over the shoulder (no over-the-shoulder staging)
            look = None
            members.append(Marker((hero_fig.focus(0.0) + doll.focus(0.0)) / 2 + np.array([0.0, 0.1, 0.0])))
            return Group(members, len(members) - 1), 0.35
    if action == "closet":
        blink = lambda t: (t % 2.7) > 0.15  # noqa: E731
        eyes = Prop(eyes_key, w(interior.CLOSET_LOCAL + np.array([-0.45, 1.75, -0.04])), heading=math.pi,
                    visible=lambda t: t > duration * 0.35 and blink(t))
        members.append(eyes)
        look = eyes
    group = Group(members, 0, look=look)
    return group, 0.12


def flash_value(flashes: list[float], t: float) -> float:
    v = 0.0
    for f in flashes:
        dt = t - f
        if 0 <= dt < 0.7:
            v += math.exp(-dt * 16) + (0.7 * math.exp(-(dt - 0.13) * 14) if dt > 0.13 else 0.0)
    return min(v, 1.0) * 0.55


class Director:
    def __init__(self, world: World, storyboard: Storyboard, durations: list[float], seed: int = 0,
                 fast_cuts: bool = True):
        self.world = world
        self.storyboard = storyboard
        self.seed = seed
        self.library = ActorLibrary(seed)
        self.library.monster_variant = getattr(storyboard, "monster", "grey") or "grey"
        self.library.hero_variant = getattr(storyboard, "hero", "") or ""
        rng = np.random.default_rng(seed + 99)
        self.scenes: list[PlannedScene] = []
        t = 0.0
        prev_mood = mood_lib.get(storyboard.scenes[0].mood)
        for scene, dur in zip(storyboard.scenes, durations):
            setting = SETTINGS[scene.setting]
            yaw = setting.view_heading + float(rng.uniform(-0.6, 0.6))
            actor, cam_scale = build_actor(scene.action, scene.setting, dur, yaw, scene.mood, self.library, rng,
                                           ground=world.ground, scene=scene)
            if scene.setting.startswith("city_") and isinstance(actor, Group) and scene.action != "hat_gift":
                actor.members += _city_life(actor.focus(0.0), dur, self.library, rng)
            fsize = float(getattr(storyboard, "figure_size", 1.0) or 1.0)
            if abs(fsize - 1.0) > 1e-3 and isinstance(actor, Group):
                _scale_figures(actor, fsize)
            if scene.no_blink and isinstance(actor, Group):  # people who stopped blinking
                for m in actor.members:
                    if isinstance(m, Figure) and m.parts:
                        key = next(iter(m.parts.values()), "")
                        name = key[4:].rsplit("_", 1)[0] if key.startswith("fig_") else ""
                        if "all" in scene.no_blink and name != "hero" or name in scene.no_blink:
                            m.blink = False
            if scene.sizes and isinstance(actor, Group):  # someone is tiny (or huge) in this scene
                for m in actor.members:
                    if isinstance(m, Figure) and m.parts:
                        key = next(iter(m.parts.values()), "")
                        name = key[4:].rsplit("_", 1)[0] if key.startswith("fig_") else ""
                        if name in scene.sizes:
                            _scale_figures(Group([m], 0), scene.sizes[name])
            target = mood_lib.get(scene.mood)
            flashes = []
            if target.lightning > 0:
                ft = t + float(rng.uniform(0.5, 1.6))
                while ft < t + dur - 0.3:
                    flashes.append(ft)
                    ft += float(rng.uniform(2.2, 4.5))
            self._assign_labels(actor, scene, storyboard)
            planned = PlannedScene(scene, t, t + dur, actor, yaw, cam_scale, prev_mood, target, flashes)
            planned.shots = plan_subshots(scene.shot, yaw, dur, actor, rng, fast_cuts)
            if scene.action in SCHOOL_TRACKED:  # one continuous shot that follows the ball
                planned.shots = [(0.0, scene.shot, yaw)]
            if scene.action == "faceoff":  # only the low angle keeps the giant and the narrator in one frame
                planned.shots = [(s0, "low_angle", y0 * 0.25 + yaw * 0.75) for s0, _, y0 in planned.shots]
            self.scenes.append(planned)
            prev_mood = target
            t += dur
        self.duration = t
        self._cursor = 0

    # ------------------------------------------------------------------ #
    @property
    def cut_times(self) -> list[float]:
        return [s.start for s in self.scenes[1:]]

    @property
    def flashes(self) -> list[float]:
        return [f for s in self.scenes for f in s.flashes]

    @property
    def sfx(self) -> list[tuple[float, str]]:
        """Sound effects implied by the scenes: (time, kind)."""
        rng = np.random.default_rng(self.seed + 5)
        out: list[tuple[float, str]] = []
        for s in self.scenes:
            a, t0, d = s.scene.action, s.start, s.duration
            if a == "lockdown":
                for k in range(14):
                    out.append((t0 + 0.8 + k * (d - 1.6) / 14 + float(rng.uniform(-0.1, 0.1)), "slam"))
            if a == "noises":
                for k in range(int(d / 0.95)):
                    out.append((t0 + 0.3 + k * 0.95, "step"))
                out.append((t0 + d * 0.2, "creak"))
            if a in ("doorway", "empty_doorway"):
                out.append((t0 + 0.1, "creak"))
            if a == "doorway":
                out.append((t0 + 0.9, "breath"))
            if a in ("doll_floor", "doll_bed", "doll_behind"):
                out.append((t0 + 0.05, "creak"))  # a tiny wooden creak each time the doll has moved
            if a == "closet":
                out.append((t0 + d * 0.12, "creak"))
                out.append((t0 + d * 0.4, "whisper"))
            members = s.actor.members if isinstance(s.actor, Group) else [s.actor]
            for m in members:
                if isinstance(m, Projectile):
                    out.append((t0 + m.t0, "toss"))
                    if t0 + m.t1 < s.end:
                        out.append((t0 + m.t1, "swish" if m.end == "in" else "bounce"))
            if a in ("class_react", "gym_react"):
                out.append((t0 + 0.05, "cheer"))
            lead = members[0] if members else None  # footsteps of whoever we follow
            if isinstance(lead, Figure) and lead.path is not None and lead.anim in ("walk", "run"):
                step = 0.45 if lead.anim == "walk" else 0.29
                k = 0.2
                while k < d - 0.2:
                    out.append((t0 + k, "step"))
                    k += step
            if a in KRAMPUS_ACTIONS:
                for k in range(int(d / 1.1)):
                    out.append((t0 + 0.2 + k * 1.1 + float(rng.uniform(-0.1, 0.1)), "bells"))
                out.append((t0 + d * 0.3, "chains"))
            if a == "lr_upstairs":
                for k in range(int(d / 1.0)):
                    out.append((t0 + 0.4 + k * 1.0, "step"))
            if a in ("lr_upstairs", "lr_hold", "lr_two"):
                for k in range(int(d / 0.75)):
                    out.append((t0 + k * 0.75, "heartbeat"))
            if a == "lr_phone" and not s.scene.chat:
                out.append((t0 + 0.2, "buzz"))
                out.append((t0 + 0.9, "buzz"))
            if s.scene.chat:  # one buzz per incoming message
                nmsg = len(s.scene.chat)
                span = max(d - 0.2 - 0.6, 0.5)
                for i, (side, _) in enumerate(s.scene.chat):
                    if side.lower() not in ("me", "i", "ich"):
                        out.append((t0 + 0.35 + i * span / nmsg, "buzz"))
            if a == "lr_door":
                out.append((t0 + d * 0.12, "creak"))
            if a == "lr_knock":
                for k in range(3):
                    out.append((t0 + 0.4 + k * 0.55, "knock"))
            if a in ("noises",) and "KRAMPUS" in getattr(self.storyboard, "wheel_pick", "").upper():
                out.append((t0 + d * 0.5, "bells"))
            for m in members:
                if isinstance(m, Figure) and m.freeze_at is not None and m.freeze_at >= 0:
                    out.append((t0 + m.freeze_at, "zap"))
                if isinstance(m, Figure) and m.unfreeze_at is not None:
                    out.append((t0 + m.unfreeze_at, "creak"))
            if a in ("noises", "doorway", "closet", "sit_up", "doll_floor", "doll_bed", "doll_behind"):
                for k in range(int(d / 0.8)):
                    out.append((t0 + k * 0.8, "heartbeat"))
        return sorted(out)

    @property
    def monster_steps(self) -> list[float]:
        out = []
        for s in self.scenes:
            members = s.actor.members if isinstance(s.actor, Group) else [s.actor]
            for m in members:
                if isinstance(m, Monster):
                    out += [s.start + t for t in m.step_times(s.duration)]
        return out

    @property
    def impacts(self) -> list[float]:
        """Moments for a dramatic musical hit (monster reveals / confrontations)."""
        hits, prev = [], None
        for s in self.scenes:
            if s.scene.action in ("monster", "standoff", "panic", "faceoff", "rampage", "street_panic",
                                  "doorway", "closet", "watch", "doll_behind", "krampus_lane", "krampus_door",
                                  "lr_upstairs", "lr_two") and \
                    prev not in ("monster", "standoff", "faceoff", "rampage", "street_panic", "doorway", "closet"):
                hits.append(s.start)
            elif getattr(s.scene, "boom", False):
                hits.append(s.start)
            prev = s.scene.action
        return hits

    @property
    def storm_spans(self) -> list[tuple[float, float]]:
        return [(s.start, s.end) for s in self.scenes if s.mood_to.rain > 0]

    def _blockers(self, ps: PlannedScene, t: float, cam) -> frozenset:
        """Extras (passers-by, the crowd) that would stand big in front of the camera somewhere in this shot are
        left out of the whole shot, so nobody's back or shoulder fills the frame and nobody pops in or out."""
        if getattr(self, "_probing", None) is not None:
            self._probing.append(cam)
            return frozenset()
        cache = self.__dict__.setdefault("_blocker_cache", {})
        key = id(ps)
        if key in cache:
            return cache[key]
        cams = []
        self._probing = cams
        try:
            for f in (0.02, 0.2, 0.4, 0.6, 0.8, 0.98):
                self.frame(ps.start + (ps.end - ps.start) * f)
        finally:
            self._probing = None
        keep = [self.library.figure("hero")]
        for name in (ps.scene.partner, ps.scene.parent, ps.scene.speaker):
            if name and name != "narrator":
                try:
                    keep.append(self.library.figure(name))
                except Exception:
                    pass
        stars = [m for m in ps.actor.members if isinstance(m, Figure) and any(m.parts == k for k in keep)]
        out = set()
        for i, m in enumerate(ps.actor.members):
            if not isinstance(m, Figure) or any(m.parts == k for k in keep) or m.label_locked or (i < 2 and ps.scene.action == "duo"):
                continue
            for k, c in enumerate(cams):
                local = (ps.end - ps.start) * (0.02, 0.2, 0.4, 0.6, 0.8, 0.98)[k]
                eye, tgt = np.asarray(c.eye, float), np.asarray(c.target, float)
                view = tgt - eye
                dist = float(np.linalg.norm(view))
                if dist < 1e-3:
                    continue
                view /= dist
                right = np.cross(view, [0.0, 1.0, 0.0])
                if np.linalg.norm(right) < 1e-3:
                    continue
                right /= np.linalg.norm(right)
                upv = np.cross(right, view)
                th = math.tan(math.radians(c.fov) / 2)
                hit = False
                for hgt in (0.35, 0.9, 1.5):  # legs, chest, head
                    q = np.asarray(m.focus(local), float) + np.array([0.0, (hgt - 1.6) * m.size, 0.0])
                    v = q - eye
                    along = float(v @ view)
                    if along <= 0.05 or along > min(0.62 * dist, dist - 2.0):
                        continue
                    x, y = float(v @ right) / along, float(v @ upv) / along
                    if abs(x) < th * 9 / 16 + 0.5 / along and abs(y) < th + 0.5 / along:
                        hit = True
                        break
                for st in stars:  # standing right in front of the narrator (or the partner) in the picture
                    h = np.asarray(st.focus(local), float) - eye
                    ah = float(h @ view)
                    q = np.asarray(m.focus(local), float) - eye
                    aq = float(q @ view)
                    if ah <= 0.5 or aq <= 0.05 or aq > ah - 0.4:
                        continue
                    dx = abs(float(q @ right) / aq - float(h @ right) / ah)
                    if dx < 0.42 * m.size / aq + 0.3 * st.size / ah:
                        hit = True
                        break
                if hit:
                    out.add(i)
                    break
        cache[key] = frozenset(out)
        return cache[key]

    def scene_at(self, t: float) -> PlannedScene:
        while self._cursor + 1 < len(self.scenes) and self.scenes[self._cursor + 1].start <= t:
            self._cursor += 1
        while self._cursor > 0 and self.scenes[self._cursor].start > t:
            self._cursor -= 1
        return self.scenes[self._cursor]

    def static_draws(self, t: float) -> list[Draw]:
        return [
            Draw("static", np.eye(4)),
            Draw("water", np.eye(4)),
            Draw("clouds", translate(t * 1.8 - 60, 0, 0)),
        ]

    def _obstacles(self, ps: PlannedScene, local: float) -> np.ndarray:
        """Static buildings plus houses currently riding on trucks."""
        dynamic = []
        members = ps.actor.members if isinstance(ps.actor, Group) else [ps.actor]
        for m in members:
            if isinstance(m, Vehicle) and ("house" in m.key or "shop" in m.key or "hall" in m.key):
                p = m.focus(local)
                dynamic.append((p[0], p[2], 8.0, 13.0, -1.0))
            elif isinstance(m, Vehicle) and m.key == "school_bus":
                p = m.focus(local)
                dynamic.append((p[0], p[2], 8.5, 13.5, -1.0))
            elif isinstance(m, Monster):
                p = m.focus(local)
                dynamic.append((p[0], p[2], 2.6 * m.size, 9.5 * m.size, -1.0))
            elif isinstance(m, Building):
                dynamic.append((m.position[0], m.position[2], 7.5, 16.0, -1.0))
        if not dynamic:
            return self.world.obstacles
        return np.concatenate([self.world.obstacles, np.array(dynamic, dtype=np.float64)])

    def frame(self, t: float):
        ps = self.scene_at(t)
        local = t - ps.start
        shot, yaw, u, _ = ps.shot_at(local)
        living = ps.scene.setting == "livingroom" or ps.scene.action in LR_ACTIONS
        cabin = ps.scene.action in CABIN_ACTIONS
        school = ps.scene.action in SCHOOL_ACTIONS
        indoor = living or cabin or ps.scene.setting == "bedroom" or ps.scene.action in INTERIOR_ACTIONS
        k = min(local / MOOD_BLEND_SECONDS, 1.0)
        mood = mood_lib.blend(ps.mood_from, ps.mood_to, k * k * (3 - 2 * k))
        if indoor or (ps.mood_from.snow > 0) != (ps.mood_to.snow > 0):  # a cut to another place: no fade
            mood = ps.mood_to
        cam: Camera = shot_camera(
            shot, u, local, ps.actor.focus, ps.actor.forward, yaw, ps.scale, ground=self.world.ground,
            look=ps.actor.look.focus if isinstance(ps.actor, Group) and ps.actor.look is not None else None,
            look_ratio=ps.actor.look_ratio if isinstance(ps.actor, Group) else None,
            obstacles=None if (indoor or school) else self._obstacles(ps, local),
            bounds=((livingroom.BOUNDS_MIN, livingroom.BOUNDS_MAX) if living else
                    (wild_mod.ROOM_MIN, wild_mod.ROOM_MAX) if cabin else
                    (school_mod.CLASS_MIN, school_mod.CLASS_MAX) if school and ps.scene.setting == "classroom" else
                    (school_mod.GYM_MIN, school_mod.GYM_MAX) if school else
                    (interior.BOUNDS_MIN, interior.BOUNDS_MAX) if indoor else self._cam_bounds(ps)),
        )
        if shot == "pov":
            cam = self._pov_camera(ps, local, u) or cam
        if living and ps.scene.action in ("lr_upstairs", "lr_hold", "lr_two") and shot != "pov":
            cam = self._stairs_camera(shot, u, local) or cam
        if living and shot == "pov" and ps.scene.pov_of:  # through the eyes of the thing on the stairs
            hero_parts = self.library.figure("hero")
            mem = ps.actor.members if isinstance(ps.actor, Group) else [ps.actor]
            me = next((m for m in mem if isinstance(m, Figure) and m.parts == hero_parts), None)
            eye = livingroom.world(livingroom.LANDING_LOCAL) + np.array([0.15 + 0.06 * math.sin(local * 0.9), 0.75, 0.2])
            tgt = livingroom.world((-0.9, 0.4, 0.85))
            tgt = tgt + np.array([0.15 * math.sin(local * 0.6), 0.0, 0.0])
            cam = Camera(tuple(eye), tuple(tgt), 64 - 8 * u)
        if living and ps.scene.action == "lr_twins":
            cam = self._twins_camera(shot, u)
        if ps.scene.action == "krampus_interview":
            cam = self._interview_camera(ps, shot, u, local) or cam
        if school:
            cam = self._school_camera(ps, shot, u, local) or cam
        if ps.scene.action in WILD_ACTIONS:
            cam = self._wild_camera(ps, shot, u, local) or cam
        if ps.scene.action in CITY_ACTIONS and shot != "pov":
            cam = self._city_camera(ps, shot, u, local) or cam
        elif ps.scene.setting.startswith("city_") and ps.scene.action in ("alone", "duo", "crowd", "walk", "run", "wave"):
            cam = self._street_camera(ps, shot, u, local)
        if living and ps.scene.action in ("lr_couch", "lr_phone") and shot != "pov":
            cam = self._couch_camera(shot, u)
        if living and ps.scene.action in ("lr_goodbye", "lr_knock"):
            cam = self._door_camera(shot, u, ps.scene.action == "lr_goodbye")
        shake = ps.actor.shake(local) if hasattr(ps.actor, "shake") else 0.0
        if shake > 0.01:
            amp = shake * 0.35 * max(1.0, ps.scale)
            jitter = np.array([math.sin(t * 91.0), math.sin(t * 77.0 + 1.0), math.sin(t * 63.0 + 2.0)]) * amp
            cam.eye = tuple(np.asarray(cam.eye) + jitter)
            cam.target = tuple(np.asarray(cam.target) + jitter * 0.6)
        hidden = self._blockers(ps, t, cam) if isinstance(ps.actor, Group) else ()
        if hidden:
            draws = self.static_draws(t) + [d for i, m in enumerate(ps.actor.members) if i not in hidden
                                            for d in m.draws(local)]
        else:
            draws = self.static_draws(t) + ps.actor.draws(local)
        if shot == "pov":  # we are looking through someone's eyes: hide their body
            hide = f"fig_{ps.scene.pov_of}_" if ps.scene.pov_of else "fig_hero_"
            draws = [d for d in draws if not d.key.startswith(hide)]
        flash = flash_value(ps.flashes, t)
        members = ps.actor.members if isinstance(ps.actor, Group) else [ps.actor]
        for m in members:
            if isinstance(m, Figure) and m.freeze_at is not None and 0 <= local - m.freeze_at < 0.25:
                flash = max(flash, 0.35 * (1 - (local - m.freeze_at) / 0.25))
        dist = float(np.linalg.norm(np.asarray(cam.eye) - np.asarray(cam.target)))
        extent = float(np.clip(dist * 0.9 + 14, 22, 320))
        extras: dict = {"lights_out": self._lights_out(ps, local), "labels": self._figure_labels(ps, local)}
        if ps.scene.reveal:  # where the answer is (for the circle overlay)
            parts = self.library.figure(ps.scene.reveal)
            mem = ps.actor.members if isinstance(ps.actor, Group) else [ps.actor]
            tgt = next((m for m in mem if isinstance(m, Figure) and m.parts == parts), None)
            if tgt is not None:
                extras["reveal"] = tgt.focus(local) + np.array([0.0, 0.55 * tgt.size, 0.0])
        if shot == "pov" and not ps.scene.pov_of:  # what "you" say can't float above your own head
            hero_parts = self.library.figure("hero")
            mem = ps.actor.members if isinstance(ps.actor, Group) else [ps.actor]
            me = next((m for m in mem if isinstance(m, Figure) and m.parts == hero_parts), None)
            if me is not None:
                extras["labels"] = [l for l in extras["labels"] if l[1] != me.current_label(local) or l[2] != me.label_style]
                if me.current_label(local):
                    extras["pov_say"] = (me.current_label(local), me.label_style)
        if indoor:
            extent = 14.0
            flicker = 1.0
            if ps.scene.action in ("noises", "doorway", "closet"):
                flicker = 0.75 + 0.25 * math.sin(t * 23.0) * math.sin(t * 7.3)
            lamp = interior.world(interior.LAMP_LOCAL + np.array([0.0, 0.15, 0.0]))
            radius = 4.5
            if living:
                lamp, radius = livingroom.world(livingroom.LAMP_LOCAL + np.array([0.0, 0.1, 0.0])), 10.0
                if ps.scene.action in ("lr_upstairs", "lr_two", "lr_hold"):
                    flicker = 0.7 + 0.3 * math.sin(t * 19.0) * math.sin(t * 5.3)
                    if (t * 3.1) % 4.0 < 0.12:
                        flicker = 0.15  # the lights cut out for a moment
            if cabin:  # an oil lantern on the desk, the radio's green display
                lamp, radius = wild_mod.room(wild_mod.LANTERN_LOCAL + np.array([0.0, 0.2, 0.0])), 7.5
                flicker = 0.88 + 0.12 * math.sin(t * 9.0) * math.sin(t * 2.3 + 1.0)
                if ps.scene.action in ("cabin_door", "cabin_window") and (t * 2.7) % 5.0 < 0.15:
                    flicker = 0.2
            extras["point_light"] = (lamp, (1.0 * flicker, 0.72 * flicker, 0.4 * flicker), radius)
            if cabin:
                g = 0.6 + 0.4 * (math.sin(t * 6.0) > -0.2)
                extras["point_light2"] = (wild_mod.room(wild_mod.RADIO_LOCAL + np.array([0.5, 0.1, 0.0])),
                                          (0.15 * g, 0.55 * g, 0.25 * g), 3.5)
            if living:  # the TV throws cold flickering light across the room
                tv = 0.75 + 0.25 * math.sin(t * 13.0) * math.sin(t * 3.7 + 1.0)
                extras["point_light2"] = (livingroom.world(livingroom.TV_LOCAL + np.array([0.6, 0.0, 0.0])),
                                          (0.45 * tv, 0.62 * tv, 0.95 * tv), 7.5)
                if ps.scene.mood.startswith("neon"):  # neon: magenta key light, cyan TV light
                    pos, col, rad = extras["point_light"]
                    k = col[0]
                    extras["point_light"] = (pos, (1.15 * k, 0.25 * k, 0.95 * k), rad * 1.1)
                    extras["point_light2"] = (extras["point_light2"][0], (0.15 * tv, 0.8 * tv, 1.25 * tv), 9.0)
        if ps.scene.setting.startswith("city_") and ps.mood_to.sun_strength < 0.6 and ps.scene.variant != "dark":
            f0 = ps.actor.focus(local)
            extras["point_light"] = (f0 + np.array([0.6, 3.4, -0.4]), (1.25, 0.95, 0.6), 13.0)
            extras["point_light2"] = (f0 + np.array([-6.0, 3.4, 0.0]), (0.55, 0.45, 0.3), 10.0)
        if school:  # ceiling lights: one warm-white light over the room
            if ps.scene.setting == "classroom":
                extras["point_light"] = (school_mod.classroom((0.0, 3.0, 0.0)), (0.55, 0.52, 0.46), 12.0)
            else:
                extras["point_light"] = (school_mod.gym((0.0, 7.5, 0.0)), (0.5, 0.48, 0.42), 24.0)
        if ps.scene.action in WILD_ACTIONS and not cabin:
            mem = ps.actor.members if isinstance(ps.actor, Group) else [ps.actor]
            if ps.scene.action == "wild_forest" and mem:  # the flashlight
                h = mem[0]
                extras["point_light"] = (h.focus(local) + h.forward(local) * 1.5 + np.array([0.0, -0.3, 0.0]),
                                         (1.25, 1.15, 0.95), 13.0)
            else:  # the porch lantern
                extras["point_light"] = (wild_mod.world(wild_mod.PORCH_LOCAL + np.array([-0.6, 2.3, 0.4])),
                                         (1.2, 0.85, 0.45), 11.0)
        return cam, mood, draws, flash, extent, extras

    def _assign_labels(self, actor: Actor, scene: Scene, board: Storyboard) -> None:
        hero_label = scene.hero_label or getattr(board, "hero_label", "")
        if hero_label == "-":  # explicitly no label in this scene
            hero_label = ""
        npc_labels = getattr(board, "npc_labels", {}) or {}
        hero_parts = self.library.figure("hero")
        members = actor.members if isinstance(actor, Group) else [actor]
        speech = getattr(board, "label_style", "") == "speech"
        for i, m in enumerate(members):
            if not isinstance(m, Figure) or m.label_locked:
                continue
            first_key = next(iter(m.parts.values()), "")
            if m.parts != hero_parts and first_key.startswith("fig_hero_"):  # the narrator in disguise: no label
                continue
            if m.parts == hero_parts:
                m.label = hero_label
                m.label_style = "danger" if hero_label.startswith("!") else "hero"
                m.label = m.label.lstrip("!")
                if speech and m.label_style == "hero":
                    m.label_style = "speech_hero"
            elif scene.npc_label == "-":  # this scene: nobody else gets a label
                m.label = ""
            elif scene.npc_label.startswith("@") and m.size >= 0.7:  # a named pool, e.g. "@real"
                pool = npc_labels.get(scene.npc_label[1:]) or []
                if pool:
                    m.label = pool[(i * 7 + len(scene.narration)) % len(pool)]
                    m.label_style = "speech" if speech else "npc"
            elif scene.npc_label and m.size >= 0.7:
                m.label, m.label_style = scene.npc_label, "speech" if speech else "npc"
            elif npc_labels and m.size >= 0.7:
                key = next(iter(m.parts.values()), "")  # e.g. "fig_rich3_torso"
                kind = next((k for k in ("rich", "poor", "guard") if f"fig_{k}" in key), "default")
                pool = npc_labels.get(kind) or npc_labels.get("default") or []
                if pool:
                    m.label = pool[(i * 7 + len(scene.narration)) % len(pool)]
                    if speech:
                        m.label_style = "speech"

    @staticmethod
    def _figure_labels(ps: PlannedScene, local: float) -> list:
        out = []
        members = ps.actor.members if isinstance(ps.actor, Group) else [ps.actor]
        for m in members:
            if isinstance(m, Figure):
                text = m.current_label(local)
                if text:
                    out.append((m.focus(local) + np.array([0.0, 1.55 * m.size, 0.0]), text, m.label_style))
        return out

    # ------------------------------------------------------------------ #
    # automatic shot QA: no black frames, no camera stuck inside a figure or wall
    # ------------------------------------------------------------------ #
    @staticmethod
    def frame_penalty(img: np.ndarray) -> float:
        a = img.astype(np.float32)
        lum = float(a.mean()) / 255.0
        g = a.mean(axis=2)
        grad = np.abs(np.diff(g, axis=1))[:-1, :] + np.abs(np.diff(g, axis=0))[:, :-1]
        # a big smooth bright area = the camera is inside / right against a head, shoulder or wall
        blob = float(((grad < 1.5) & (a.max(axis=2)[:-1, :-1] > 110)).mean())
        smooth = float((grad < 1.5).mean())  # camera inside a wall: almost no edges anywhere
        h, w = g.shape
        bh, bw = h // 16, w // 12
        blocks = g[:bh * 16, :bw * 12].reshape(16, bh, 12, bw).std(axis=(1, 3))
        busy = float((blocks > 6).mean())
        return (max(0.0, 0.035 - lum) * 25.0 + max(0.0, blob - 0.56) * 4.0
                + max(0.0, smooth - 0.92) * 10.0 + max(0.0, 0.2 - busy) * 5.0)

    def qa_fix(self, render, log=None) -> int:
        """render(t) -> RGB frame. Replaces failing sub-shots; returns the number of shots fixed."""
        candidates = ("medium", "player_cam", "low_angle", "dolly_in", "closeup", "crane_up", "aerial_orbit",
                      "side_track", "pull_back")
        fixed = 0
        for ps in self.scenes:
            for i, (st, shot, yaw) in enumerate(list(ps.shots)):
                if (shot in ("pov", "medium_low") or ps.scene.action in ("faceoff", "krampus_interview")
                        or ps.scene.action in LR_ACTIONS or ps.scene.action in CITY_ACTIONS
                        or ps.scene.action in SCHOOL_ACTIONS
                    or (ps.scene.setting.startswith("city_") and ps.scene.action in ("alone", "duo", "crowd", "walk"))):
                    # composed on purpose (fixed living-room cameras, POV, the giant face-off)
                    continue
                end = ps.shots[i + 1][0] if i + 1 < len(ps.shots) else ps.duration

                def score(sh, yw):
                    ps.shots[i] = (st, sh, yw)
                    self._cursor = 0
                    return max(self.frame_penalty(render(ps.start + st + (end - st) * f)) for f in (0.15, 0.55, 0.92))

                best = (score(shot, yaw), shot, yaw)
                if best[0] <= 0:
                    continue
                for k, alt in enumerate(c for c in candidates if c != shot):
                    for dy in (0.0, 0.9, -0.9):
                        p = score(alt, yaw + dy)
                        if p < best[0]:
                            best = (p, alt, yaw + dy)
                        if p <= 0:
                            break
                    if best[0] <= 0:
                        break
                ps.shots[i] = (st, best[1], best[2])
                fixed += 1
                if log:
                    log(f"QA: scene '{ps.scene.action}' shot {i}: {shot} -> {best[1]} (penalty {best[0]:.2f})")
        self._cursor = 0
        return fixed

    def _interview_camera(self, ps, shot: str, u: float, local: float):
        """Two-shot of the reporter and Krampus, or over the reporter's shoulder onto Krampus' face."""
        mem = ps.actor.members if isinstance(ps.actor, Group) else [ps.actor]
        figs = [m for m in mem if isinstance(m, Figure)]
        if len(figs) < 2:
            return None
        rep, k = figs[0], figs[1]
        e = u * u * (3 - 2 * u)
        a, b = rep.focus(local), k.focus(local)
        mid = (a + b) / 2
        across = b - a
        across[1] = 0.0
        across /= np.linalg.norm(across) + 1e-9
        toward = np.array([math.sin(ps.yaw), 0.0, math.cos(ps.yaw)])
        up = np.array([0.0, 1.0, 0.0])
        if shot in ("closeup", "dolly_in"):  # over the reporter's shoulder, on Krampus' face
            eye = a - across * (1.4 - 0.3 * e) + toward * 1.3 + up * 0.5
            return Camera(tuple(eye), tuple(b + up * 0.6), 46)
        if shot in ("low_angle", "crane_up"):  # looking up at Krampus
            eye = b - across * 3.2 + toward * 2.2 - up * 1.1
            return Camera(tuple(eye), tuple(b + up * 1.2), 56)
        side_sign = 1.0 if np.dot(toward, np.cross(up, across)) >= 0 else -1.0
        eye = mid - across * 2.6 + np.cross(up, across) * side_sign * (6.0 - 1.0 * e) + up * 0.6
        return Camera(tuple(eye), tuple(mid + up * 0.2), 52)

    def _school_camera(self, ps, shot: str, u: float, local: float):
        """Composed shots for the classroom and the gym; throws get one camera that follows the ball."""
        from . import school as sc
        C, G = sc.classroom, sc.gym
        e = u * u * (3 - 2 * u)
        a = ps.scene.action
        mem = ps.actor.members if isinstance(ps.actor, Group) else [ps.actor]
        close = shot in ("closeup", "dolly_in")
        low = shot in ("low_angle", "crane_up")
        wide = shot in ("aerial_orbit", "pull_back", "top_down", "flyover")
        up = np.array([0.0, 1.0, 0.0])
        hero_parts = self.library.figure("hero")
        legend_parts = self.library.figure("legend")

        def fig(parts):
            return next((m for m in mem if isinstance(m, Figure) and m.parts == parts), None)

        def head(m, fallback):
            if m is None:
                return np.asarray(fallback, dtype=np.float64)
            return m.focus(local) + up * ((0.72 if m.anim == "sit" else 0.25) * m.size)

        if a in ("class_friend", "class_shock", "class_pair"):
            hero_f, friend_f = (mem[0], mem[1]) if a == "class_shock" else (mem[1], mem[0])
            hp = head(hero_f, C((-3.0, 1.6, 5.2)))
            fp = head(friend_f, C((0.0, 1.6, 5.2)))
            if a == "class_pair" or (not close and a == "class_shock" and wide):
                mid = (hp + fp) / 2
                return Camera(tuple(mid + np.array([0.4, 1.3, -5.2 + 0.6 * e])), tuple(mid - up * 0.2), 40)
            if a == "class_friend":  # long lens on the friend: the thought appears above his head
                return Camera(tuple(fp + np.array([1.6, 1.2, -5.5 + 0.8 * e])), tuple(fp + up * 0.15), 30 - 3 * e)
            # shock: slow push-in on the narrator's face, slightly from below the friend's side
            return Camera(tuple(hp + np.array([1.2, 0.5, -3.6 + 1.6 * e])), tuple(hp), 22 - 4 * e)
        if a in ("class_intro", "class_teacher", "class_newkid", "class_react", "class_legend"):
            # every classroom camera stays above the seated heads (they are 2.3 m tall blocky kids);
            # "close" shots are long lenses from far away, so nobody ever sits between camera and subject
            if a == "class_legend":  # from above and behind the narrator, down the room to the far trash can
                hp = head(fig(hero_parts), C((-3.0, 1.8, 5.2)))
                trash = C(sc.TRASH + np.array([0.0, 0.5, 0.0]))
                if close:  # long lens from above his head: far away, tiny, untouched for 20 years
                    return Camera(tuple(hp + np.array([0.4, 2.1, 0.3])), tuple(trash), 16 - 3 * e)
                return Camera(tuple(hp + np.array([0.5, 1.9, 0.8 - 0.15 * e])), tuple(trash + up * 0.6), 44)
            if a == "class_teacher":
                tp = head(fig(self.library.figure("teacher")), C((0.6, 2.0, -5.4)))
                if close or low:
                    return Camera(tuple(C((1.5, 4.0, 2.0))), tuple(tp - up * 0.25), 24 - 2 * e)
                return Camera(tuple(C((1.5, 3.9, 0.5 + 0.4 * e))), tuple(tp - up * 0.4), 50)
            if a == "class_newkid":
                lp = head(fig(legend_parts), C((1.5, 2.0, 0.0)))
                return Camera(tuple(C((2.4, 3.7, 6.1))), tuple(lp - up * 0.3), 24 if close else 32)
            if a == "class_react":  # the whole class, from the board or from the back corner
                return Camera(tuple(C((8.0 - 0.8 * e, 3.8, -5.9))), tuple(C((-1.5, 0.8, 2.5))), 62)
            if close:  # long lens from the front corner, diagonally over the rows
                anim_parts = hero_parts
                hp = head(fig(anim_parts), C((-3.0, 1.8, 5.2)))
                eye = np.minimum(np.maximum(hp + np.array([3.4, 1.7, -7.5]), sc.CLASS_MIN), sc.CLASS_MAX)
                return Camera(tuple(eye), tuple(hp - up * 0.3), 22 - 2 * e)
            if low or a == "class_react":  # from the board, over the whole class
                return Camera(tuple(C((8.0 - 0.6 * e, 3.7, -5.9))), tuple(C((-1.5, 0.8, 2.5))), 62)
            if wide:
                return Camera(tuple(C((8.3, 3.9, 6.0))), tuple(C((-1.0, 0.5, -3.0))), 62)
            return Camera(tuple(C((-8.3 + 0.5 * e, 3.8, 6.0))), tuple(C((1.2, 0.5, -3.2))), 60)
        if a == "class_throw":
            thrower = mem[0]
            ball = next((m for m in mem if isinstance(m, Projectile)), None)
            tp = thrower.focus(local)
            if ball is None:
                return None
            bp = ball.position(local)
            if local < ball.t0 - 0.05:  # profile shot from above the thrower's own (empty) desk
                k = min(1.0, local / max(ball.t0, 0.1))
                fw = thrower.forward(local)  # from in front of the thrower, above the seated heads
                eye = tp + fw * 4.2 + up * 2.0
                eye = np.minimum(np.maximum(eye, sc.CLASS_MIN), sc.CLASS_MAX)
                return Camera(tuple(eye), tuple(tp - up * 0.2), 58 - 6 * k)
            # follow the ball from the side, then settle on where it lands
            land = ball.position(ball.t1 + 0.6)
            k = min(1.0, max(0.0, (local - ball.t0) / max(ball.t1 - ball.t0, 0.1)))
            look = bp if k < 1.0 else (land + up * 0.25 if ball.end == "in" else np.asarray(ball.p1, float))
            eye = look + (np.array([-1.8, 1.3, 1.8]) if ball.end == "in" else np.array([1.8, 0.4, 4.2]))
            eye = np.minimum(np.maximum(eye, sc.CLASS_MIN), sc.CLASS_MAX)
            eye[1] = min(max(eye[1], sc.SCHOOL[1] + 2.7), sc.SCHOOL[1] + sc.CH - 0.3)
            return Camera(tuple(eye), tuple(look), 54)
        if a == "gym_crowd" and ps.scene.speaker == "legend":  # whoever talks is the one on screen
            lp = head(fig(legend_parts), G((0.6, 1.75, 1.6)))
            return Camera(tuple(lp + np.array([-1.2, 0.2, -4.2 + 0.4 * e])), tuple(lp - up * 0.2), 40 - 4 * e)
        if a == "gym_crowd":
            p = fig(self.library.figure("principal"))
            pp = p.focus(local) if p else G((-1.5, 1.6, 1.2))
            if close:
                return Camera(tuple(pp + np.array([-1.4, 0.4, -4.6 + 0.4 * e])), tuple(pp + up * 0.1), 44)
            if low:
                return Camera(tuple(G((-3.0, 0.6, 7.0))), tuple(G((0.0, 2.6, -6.0))), 64)
            return Camera(tuple(G((-9.0 + 2.0 * e, 3.6, 7.6))), tuple(G((0.0, 1.6, -3.0))), 60)
        if a == "gym_react":
            return Camera(tuple(G((sc.GX - 1.5, 4.2, 7.5))), tuple(G((2.0, 1.2, -2.5))), 64)
        if a == "gym_shot":
            shooter = mem[0]
            ball = next((m for m in mem if isinstance(m, Projectile)), None)
            sp = shooter.focus(local)
            rim = G(sc.HOOP)
            if ball is None:
                return None
            if local < ball.t0 - 0.05:  # behind the shooter, low: the hoop is tiny and far away
                k = min(1.0, local / max(ball.t0, 0.1))
                return Camera(tuple(sp + np.array([-4.6 + 1.0 * k, 0.4, 2.4])), tuple(rim + np.array([0.0, -0.6, 0.0])),
                              44 - 6 * k)
            bp = ball.position(local)
            k = min(1.0, max(0.0, (local - ball.t0) / max(ball.t1 - ball.t0, 0.1)))
            if k < 1.0:  # follow the ball through the air, the crowd and the hoop in the background
                eye = bp + np.array([-3.5, 0.2, 4.2])
                eye[1] = max(1.0, min(eye[1], sc.GH - 1.0))
                return Camera(tuple(eye), tuple(bp * 0.7 + rim * 0.3), 52)
            # under the hoop, looking up at the net as the ball drops through
            return Camera(tuple(rim + np.array([-1.6, -1.9, 1.6])), tuple(rim + np.array([0.0, -0.4, 0.0])), 54)
        return None

    def _wild_camera(self, ps, shot: str, u: float, local: float):
        """Composed shots for the wilderness station (outside) and the room inside it."""
        from . import wild as wd
        e = u * u * (3 - 2 * u)
        W, R = wd.world, wd.room
        a = ps.scene.action
        mem = ps.actor.members if isinstance(ps.actor, Group) else [ps.actor]
        hero = mem[0]
        h = hero.focus(local)
        close = shot in ("closeup", "dolly_in")
        low = shot in ("low_angle", "crane_up")
        wide = shot in ("aerial_orbit", "pull_back", "top_down", "flyover")
        if a == "wild_arrive":
            if wide:
                return Camera(tuple(W((-14.0 + 4 * e, 16.0 - 3 * e, -48.0))), tuple(W((0.0, 3.0, 4.0))), 52)
            if close:
                return Camera(tuple(h + np.array([1.2, 0.3, 3.2])), tuple(h + np.array([0.0, 0.1, 0.0])), 46)
            return Camera(tuple(h + np.array([2.8, 0.8, -7.0 + e])), tuple(h + np.array([0.0, 0.2, 6.0])), 56)
        if a == "wild_porch":
            if len(mem) > 1:  # over the shoulder into the forest, it is standing there
                t = mem[1].focus(local)
                if close:
                    return Camera(tuple(t + np.array([0.6, 0.0, 6.0 - 1.5 * e])), tuple(t + np.array([0.0, 0.4, 0.0])), 40)
                return Camera(tuple(h + np.array([1.2, 0.5, 2.2])), tuple(t + np.array([0.0, 1.0, 0.0])), 50)
            if close:
                return Camera(tuple(h + np.array([0.9, 0.1, -2.8 + 0.5 * e])), tuple(h + np.array([0.0, 0.0, 0.0])), 46)
            if wide:
                return Camera(tuple(W((12.0 - 4 * e, 9.0, -22.0))), tuple(W((0.0, 2.5, 9.0))), 56)
            return Camera(tuple(h + np.array([3.5, 0.6 - 0.2 * e, -6.5 + e])), tuple(h + np.array([-0.5, -0.2, 2.0])), 54)
        if a == "wild_tower":
            top = h
            if len(mem) > 1:
                t = mem[1].focus(local)
                if close:  # from the tower down to it
                    return Camera(tuple(top + np.array([0.6, 0.4, 0.5])), tuple(t), 26 - 4 * e)
                back = t - top
                back[1] = 0.0
                back /= np.linalg.norm(back) + 1e-9
                side = np.array([back[2], 0.0, -back[0]])
                return Camera(tuple(t + back * (6.5 - e) + side * 3.0 + np.array([0.0, -1.2, 0.0])),
                              tuple(top + np.array([0.0, -3.0, 0.0])), 62)
            if close:
                return Camera(tuple(top + np.array([0.8, 0.2, -3.0 + 0.6 * e])), tuple(top), 46)
            return Camera(tuple(W(wd.TOWER_LOCAL + np.array([10.0 - 2 * e, 7.0 + 3 * e, -16.0]))),
                          tuple(top + np.array([0.0, -2.0, 0.0])), 58)
        if a == "wild_stairs":
            if len(mem) > 1 and (close or low):  # looking up the stairs: something is on the landing
                t = mem[1].focus(local)
                return Camera(tuple(h + np.array([0.0, 0.3, 0.9])), tuple(t + np.array([0.0, 0.3, 0.0])), 50)
            if close:  # his feet on the steps, counting
                return Camera(tuple(h + np.array([1.6, -0.6, -1.4])), tuple(h + np.array([0.0, -1.0, -0.3])), 50)
            return Camera(tuple(h + np.array([4.8 - 0.6 * e, 0.6, 1.5])), tuple(h + np.array([-0.4, 0.2, -0.6])), 56)
        if a == "wild_hide":
            if len(mem) > 1 and not close:  # over the woodpile: it walks past
                t = mem[1].focus(local)
                return Camera(tuple(h + np.array([2.6, 1.5, 1.4])), tuple(t + np.array([0.0, -0.5, 0.0])), 54)
            return Camera(tuple(h + np.array([0.9, 0.4, -4.2 + 0.6 * e])), tuple(h + np.array([-0.6, -0.4, 0.0])), 56)
        if a == "wild_forest":
            fw = hero.forward(local)
            side = np.array([fw[2], 0.0, -fw[0]])
            if len(mem) > 1 and (close or low):  # look back: it is right there between the trees
                t = mem[1].focus(local)
                return Camera(tuple(h + fw * 1.2 + np.array([0.0, 0.2, 0.0])), tuple(t), 44)
            if close:
                return Camera(tuple(h + fw * 2.6 + side * 0.5), tuple(h), 46)
            return Camera(tuple(h - fw * 5.5 + side * 1.6 + np.array([0.0, 0.9, 0.0])), tuple(h + fw * 4.0), 58)
        if a == "wild_thing":
            t = hero.focus(local)
            if close:
                return Camera(tuple(t + np.array([0.4, 0.2, -3.4 + 0.6 * e])), tuple(t + np.array([0.0, 0.5, 0.0])), 42)
            if low:
                return Camera(tuple(t + np.array([2.0, -2.0, -5.0])), tuple(t + np.array([0.0, 1.4, 0.0])), 60)
            return Camera(tuple(t + np.array([-3.5 + e, 0.6, -9.0])), tuple(W((0.0, 2.2, 12.0))), 50)
        # ---- inside
        if a == "cabin_note":
            n = R(wd.NOTE_LOCAL)
            if close:
                return Camera(tuple(n + np.array([-0.5, -0.1, 1.8 - 0.3 * e])), tuple(n + np.array([0.2, -0.15, 0.0])), 48)
            nl = wd.NOTE_LOCAL
            return Camera(tuple(R((nl[0] + 1.6 - 0.2 * e, 1.75, -wd.RZ + 2.5))), tuple(R((nl[0] + 0.2, 1.45, -wd.RZ + 0.5))), 58)
        if a == "cabin_radio":
            r = R(wd.RADIO_LOCAL)
            if close:
                return Camera(tuple(r + np.array([1.25, 0.3, -1.7 + 0.3 * e])), tuple(r + np.array([0.6, 0.15, 0.0])), 50)
            if low:
                return Camera(tuple(r + np.array([1.6, -0.3, -2.2])), tuple(h + np.array([0.0, 0.1, 0.0])), 58)
            dl = wd.DESK_LOCAL
            return Camera(tuple(R((-wd.RX + 2.7, 2.35, dl[2] + 3.2 - 0.3 * e))), tuple(R((-wd.RX + 0.9, 1.05, dl[2]))), 66)
        if a == "cabin_window":
            wpos = R(wd.WINDOW_LOCAL)
            if len(mem) > 1 and close:
                t = mem[1].focus(local)
                return Camera(tuple(wpos + np.array([0.05, 0.0, -0.6])), tuple(t + np.array([0.0, 0.5, 0.0])), 34 - 4 * e)
            if close:
                return Camera(tuple(h + np.array([0.6, 0.2, 1.0])), tuple(h + np.array([0.0, 0.0, 0.0])), 48)
            return Camera(tuple(wpos + np.array([1.4 - 0.2 * e, 0.15, -2.8])), tuple(wpos + np.array([-0.2, -0.15, 0.0])), 56)
        if a == "cabin_stairs":
            hatch = R(wd.HATCH_LOCAL)
            if ps.scene.variant == "eyes":  # from below the opening: two glints up in the black attic
                return Camera(tuple(R((2.4 + 0.1 * e, 1.35, 1.75))), tuple(hatch + np.array([0.0, -0.45, 0.0])), 56 - 10 * e)
            if low:  # looking up into the black hatch
                return Camera(tuple(h + np.array([-0.9, -0.1, -0.5])), tuple(hatch + np.array([0.0, -0.2, 0.0])), 52)
            if close:  # his boots on the steps
                feet = h - np.array([0.0, 1.4, 0.0])
                return Camera(tuple(feet + np.array([-1.1, 0.5, -1.5 + 0.3 * e])), tuple(feet + np.array([0.2, 0.1, 0.0])), 48)
            return Camera(tuple(R((0.2 + 0.3 * e, 1.6, -1.2))), tuple(h + np.array([0.3, -0.1, 0.0])), 58)
        if a == "cabin_hide":
            door = R(wd.DOOR_LOCAL + np.array([0.0, 0.35, 0.0]))
            bx, _, bz = wd.BUNK_LOCAL
            # first person from under the high bed: bed frame above, floor below, the light under the door
            eye = R((bx - 0.25, 0.32, bz - 0.25)) + np.array([0.02 * math.sin(local * 1.3), 0.01 * math.sin(local * 2.1), 0.0])
            gap = R(wd.DOOR_LOCAL + np.array([0.0, 0.3, 0.0]))
            return Camera(tuple(eye), tuple(gap), (40 if close else 54) - 5 * e)
        if a == "cabin_door":
            d = R(wd.DOOR_LOCAL + np.array([0.0, 1.2, 0.0]))
            if close:
                return Camera(tuple(d + np.array([0.3, 0.1, 1.6 - 0.4 * e])), tuple(d), 48)
            return Camera(tuple(R((-1.8 + 0.3 * e, 1.8, 2.3))), tuple(d + np.array([0.0, -0.2, 0.0])), 58)
        # bunk
        if close:
            return Camera(tuple(h + np.array([-1.1, 0.7, 0.3])), tuple(h), 50)
        return Camera(tuple(R((-1.5, 2.1, 2.2))), tuple(h + np.array([0.0, -0.2, -0.3])), 60)

    @staticmethod
    def _street_camera(ps, shot: str, u: float, local: float):
        """Everyday city scenes: the camera stands out on the street and looks at the people on the sidewalk,
        with the skyscrapers behind them (never inside a lamp post or a facade)."""
        from . import city as cty
        e = u * u * (3 - 2 * u)
        p = ps.actor.focus(local)
        side_z = 1.0 if p[2] - cty.CITY[2] < 0 else -1.0  # from the sidewalk towards the middle of the avenue
        f = np.array([0.75 if math.sin(ps.yaw) >= 0 else -0.75, 0.0, side_z])  # diagonal: the street recedes
        f /= np.linalg.norm(f)
        fw = ps.actor.forward(local)  # prefer the side the person faces, so we see faces, not backs
        if abs(fw[0]) > 0.3:
            f = np.array([0.75 if fw[0] > 0 else -0.75, 0.0, side_z])
            f /= np.linalg.norm(f)
        side = np.array([f[2], 0.0, -f[0]])
        up = np.array([0.0, 1.0, 0.0])
        if ps.scene.action == "duo" and isinstance(ps.actor, Group):  # frame the pair, not just the narrator
            two = [m for m in ps.actor.members if isinstance(m, Figure)][:2]
            if len(two) == 2:
                a, b = two[0].focus(local), two[1].focus(local)
                if shot in ("closeup", "dolly_in"):  # close on the partner: the one the story is about
                    q = b if ps.scene.partner else a
                    return Camera(tuple(q + f * (4.6 - 0.5 * e) - side * 0.6 + up * 0.2), tuple(q + up * 0.05), 40)
                p = (a + b) * 0.5
                return Camera(tuple(p + f * (8.0 - 1.2 * e) + side * (0.8 * math.sin(u * 2.0)) + up * 1.2),
                              tuple(p - up * 0.25), 52)
        if shot in ("closeup", "dolly_in"):
            return Camera(tuple(p + f * (5.0 - 0.6 * e) + side * 0.5 + up * 0.25), tuple(p + up * 0.05), 42)
        if shot in ("low_angle", "crane_up"):
            return Camera(tuple(p + f * 6.0 + side * 1.2 - up * 0.8), tuple(p + up * 1.2), 58)
        if shot in ("aerial_orbit", "pull_back", "top_down", "flyover"):  # drone shot over the avenue
            ang = 0.6 * u
            orbit = f * math.cos(ang) + side * math.sin(ang)
            return Camera(tuple(p + orbit * (14.0 + 6.0 * e) + up * (11.0 + 6.0 * e)), tuple(p + up * 0.5), 58)
        if shot in ("side_track", "player_cam") and ps.scene.action in ("walk", "run"):  # down the street, with them
            along = np.array([-1.0, 0.0, 0.0])  # the partner always stands on the +x side: never shoot through them
            return Camera(tuple(p + along * (9.0 - 1.5 * e) + f * 1.2 + up * 1.6), tuple(p - along * 6.0 - up * 0.4), 56)
        return Camera(tuple(p + f * (9.5 - 1.5 * e) + side * (2.0 * math.sin(u * 2.0)) + up * 1.4), tuple(p - up * 0.2), 56)

    def _city_camera(self, ps, shot: str, u: float, local: float):
        """Fixed compositions for the Zero City scenes (the man with the hat, the monument, the doorstep)."""
        from . import city as cty
        e = u * u * (3 - 2 * u)
        mem = ps.actor.members if isinstance(ps.actor, Group) else [ps.actor]
        f = np.array([math.sin(ps.yaw), 0.0, math.cos(ps.yaw)])  # from the subject towards the camera
        side = np.array([f[2], 0.0, -f[0]])
        up = np.array([0.0, 1.0, 0.0])
        action = ps.scene.action
        if action == "hat_gift":
            hat = next((m for m in mem if isinstance(m, Prop)), None)
            if hat is None:
                return None
            p = hat.position + np.array([0.0, 0.8, 0.0])
            if shot in ("closeup", "dolly_in"):
                return Camera(tuple(p + np.array([1.2, 1.0, 2.6 - 0.6 * e])), tuple(p), 46)
            return Camera(tuple(p + np.array([3.5 - 0.8 * e, 2.2, 6.5 - 1.0 * e])), tuple(p + np.array([0.0, 0.8, 0.0])), 52)
        if action == "zero_pride":
            mon = cty.world(cty.MONUMENT_LOCAL)
            stage = ps.actor.focus(local)
            if shot in ("closeup", "dolly_in"):
                return Camera(tuple(stage + f * (4.0 - 0.8 * e) + up * 0.2 + side * 0.8), tuple(stage + up * 0.3), 50)
            eye = stage + f * (11.0 - 2.0 * e) + side * (3.0 * math.sin(u * 2)) + up * 1.2
            return Camera(tuple(eye), tuple(mon + up * 6.0), 62)
        man_parts = self.library.figure((ps.scene.partner or "mayor") if action == "mayor_speech" else "hat_man")
        man = next((m for m in mem if isinstance(m, Figure) and m.parts == man_parts), None)
        if man is None:
            return None
        m = man.focus(local)
        k_sz = max(man.size, 0.3)  # a tiny person gets a tiny, close camera
        if k_sz < 0.6:
            if shot in ("closeup", "dolly_in", "low_angle", "crane_up"):
                return Camera(tuple(m + f * (3.0 * k_sz + 0.6) + up * 0.1), tuple(m), 40)
            return Camera(tuple(m + f * (9.0 * k_sz + 2.0) + side * 1.0 + up * (1.0 * k_sz + 0.5)), tuple(m - up * 0.2), 52)
        if action == "hat_walk":
            f = np.array([math.sin(ps.yaw), 0.0, math.cos(ps.yaw)])
        if shot in ("closeup", "dolly_in") and action != "hat_walk":  # a walking man walks into a close camera
            return Camera(tuple(m + f * (3.6 - 0.6 * e) + side * 0.7 + up * 0.35), tuple(m + up * 0.25), 46)
        if shot in ("low_angle", "crane_up"):
            return Camera(tuple(m + f * 6.5 + side * 1.5 - up * 1.0), tuple(m + up * 0.9), 58)
        dist = 13.0 if action in ("zero_panic", "hat_trial") else 9.0
        sgn = -1.0 if action == "mayor_speech" else 1.0  # the narrator listens on the +side: stay clear of him
        return Camera(tuple(m + f * (dist - 1.5 * e) + side * sgn * (2.5 + 1.5 * math.sin(u * 2)) + up * 1.8),
                      tuple(m - up * 0.5), 56)

    @staticmethod
    def _couch_camera(shot: str, u: float):
        """The kids on the couch, seen from the TV side (no lamp or couch back in the way)."""
        e = u * u * (3 - 2 * u)
        W = livingroom.world
        if shot in ("closeup", "dolly_in"):
            return Camera(tuple(W((-3.0 + 0.35 * e, 1.6, 1.7))), tuple(W((0.5, 1.3, 1.68))), 52)
        if shot in ("player_cam", "side_track", "low_angle", "crane_up"):
            return Camera(tuple(W((-2.7 + 0.2 * e, 2.1, -0.9 + 0.3 * e))), tuple(W((0.5, 1.1, 1.6))), 58)
        return Camera(tuple(W((-4.0 + 0.25 * e, 1.75, 1.6 + 0.3 * math.sin(u * 2.5)))), tuple(W((0.5, 1.2, 1.55))), 60)

    @staticmethod
    def _twins_camera(shot: str, u: float):
        e = u * u * (3 - 2 * u)
        tgt = livingroom.world((-0.3, 1.45, -1.2))
        if shot in ("closeup", "dolly_in"):
            return Camera(tuple(livingroom.world((-0.3, 1.95, 3.5 - 0.5 * e))), tuple(livingroom.world((-0.3, 1.6, -1.2))), 54)
        return Camera(tuple(livingroom.world((-0.3 + 0.25 * math.sin(u * 3), 1.6, 3.7 - 0.3 * e))), tuple(tgt), 62)

    @staticmethod
    def _door_camera(shot: str, u: float, goodbye: bool = False):
        """Looking from the room towards the front door, the kids in the foreground."""
        e = u * u * (3 - 2 * u)
        door = livingroom.world((-2.9, 1.45, 3.4))
        if goodbye:  # behind the boys, mom at the door facing us
            mom_head = livingroom.world((-2.7, 2.05, 2.9))
            eye = livingroom.world((-0.2 - 0.3 * e, 2.05, -1.4 + 0.4 * e))
            return Camera(tuple(eye), tuple(mom_head), 34 if shot in ("closeup", "dolly_in") else 50)
        if shot in ("closeup", "dolly_in"):  # from beside the TV, tight on the door
            eye = livingroom.world((-4.2, 1.85, 0.0 + 0.5 * e))
            return Camera(tuple(eye), tuple(door + np.array([0.3, 0.0, 0.0])), 46)
        eye = livingroom.world((-4.55, 2.3, -3.5 + 0.4 * e))  # wide: the door and the boys staring at it
        return Camera(tuple(eye), tuple(livingroom.world((-1.95, 1.3, 1.9))), 66)

    @staticmethod
    def _stairs_camera(shot: str, u: float, local: float):
        """Fixed compositions for the thing on the stairs: wide from the couch, or close on its face."""
        head = livingroom.world(livingroom.LANDING_LOCAL + np.array([0.0, 2.35, 0.0]))
        e = u * u * (3 - 2 * u)
        if shot == "closeup":  # her face, slowly pushing in
            eye = head + np.array([0.45 - 0.1 * e, -0.45, 3.4 - 0.8 * e])
            return Camera(tuple(eye), tuple(head + np.array([0.0, -0.35, 0.0])), 50)
        if shot in ("crane_up", "dolly_in"):  # half-close: her whole body on the stairs, pushing in
            eye = head + np.array([0.9 - 0.2 * e, -0.9, 5.0 - 1.2 * e])
            return Camera(tuple(eye), tuple(head + np.array([0.0, -0.8, 0.0])), 52)
        eye = livingroom.world((2.3 - 0.5 * e, 1.25, 2.9 - 0.7 * e))
        return Camera(tuple(eye), tuple(head + np.array([0.0, -0.9, 0.0])), 62)

    def _pov_camera(self, ps: PlannedScene, local: float, u: float):
        hero_parts = self.library.figure(ps.scene.pov_of or "hero")
        members = ps.actor.members if isinstance(ps.actor, Group) else [ps.actor]
        hero = next((m for m in members if isinstance(m, Figure) and m.parts == hero_parts), None)
        if hero is None:
            return None
        head = hero.focus(local) + np.array([0.0, 0.45 * hero.size, 0.0])
        fw = hero.forward(local)
        look = None
        if isinstance(ps.actor, Group) and ps.actor.look is not None:
            look = ps.actor.look.focus(local)
        elif isinstance(ps.actor, Group):
            others = [m for m in members if m is not hero and isinstance(m, Figure)]
            if others:
                look = others[0].focus(local)
        eye = head - fw * 0.6
        if look is not None and np.linalg.norm(look - eye) > 1.0:
            target = look
        else:
            target = eye + fw * 10.0 + np.array([0.0, -1.2, 0.0])
        # a little handheld head bob
        eye = eye + np.array([math.sin(local * 2.1) * 0.03, math.sin(local * 4.2) * 0.04, 0.0])
        return Camera(tuple(eye), tuple(target), 68)

    @staticmethod
    def _cam_bounds(ps: PlannedScene):
        cy = SETTINGS[ps.scene.setting].cam_y
        if not cy:
            return None
        return (np.array([-1e9, cy[0], -1e9]), np.array([1e9, cy[1], 1e9]))

    def _lights_out(self, ps: PlannedScene, local: float) -> float:
        """Radius around the town centre in which all windows are dark (-1: none)."""
        idx = self.scenes.index(ps)
        if ps.scene.action == "lockdown":
            return max(-1.0, (local - 0.8) * 70.0)
        if any(s.scene.action == "lockdown" for s in self.scenes[:idx]):
            return 1e5
        return -1.0
