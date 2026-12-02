"""WorldForge MJCF Builder — Deterministic compiler from SceneGraph to MuJoCo 3.x XML.

Design notes
------------
* Coordinate frame: MuJoCo world-Z is up. The tabletop is a plane geom at
  ``z = scene.table_z``.
* Robotic arm: Standard NVIDIA / Isaac Lab manipulation embodiment — 7-DoF
  Franka Emika Panda arm + 2-finger parallel-jaw Franka Hand (vendored from
  Google DeepMind MuJoCo Menagerie ``franka_emika_panda``, Apache-2.0).
  Mounted at ``(0.0, 0.46, scene.table_z)`` facing ``-Y`` over the tabletop
  (``quat="0.7071068 0 0 -0.7071068"``) with gravity compensation
  (``gravcomp="1"``), joint position actuators ``actuator1..actuator7``,
  independent finger position actuators ``finger_actuator_1/2``, and TCP grasp
  site ``ee_site`` at ``pos="0 0 0.092"`` on ``hand``.
* Visual/collision groups: Panda visual meshes live in ``group="2"`` and
  collision geoms + ``ee_site`` live in ``group="3"`` (with ``contype="0"
  conaffinity="1"`` on hand/finger pads so the arm collides with table/objects
  without self-collision or finger-on-finger chatter). Frame 0 perception and
  Stage 8 Render+Diff hide ``group="2"`` and sites so the arm never occludes
  tabletop objects.
"""

from __future__ import annotations

import copy
import math
import random
import xml.etree.ElementTree as ET
from functools import lru_cache
from pathlib import Path
from typing import TYPE_CHECKING

import yaml

if TYPE_CHECKING:
    from src.schema.scene_graph import SceneGraph

_MATERIALS_PATH = Path(__file__).resolve().parents[2] / "configs" / "materials.yaml"
PANDA_DIR = Path(__file__).resolve().parent / "assets" / "franka_panda"
PANDA_ASSETS_DIR = PANDA_DIR / "assets"
_PANDA_MJX_XML = PANDA_DIR / "mjx_panda.xml"

PANDA_BODY_NAMES: tuple[str, ...] = (
    "link0",
    "link1",
    "link2",
    "link3",
    "link4",
    "link5",
    "link6",
    "link7",
    "hand",
    "left_finger",
    "right_finger",
)

PANDA_JOINT_NAMES: tuple[str, ...] = (
    "joint1",
    "joint2",
    "joint3",
    "joint4",
    "joint5",
    "joint6",
    "joint7",
    "finger_joint1",
    "finger_joint2",
)


def get_panda_assets_dir() -> Path:
    """Return the local directory containing vendored Franka Panda mesh assets."""
    return PANDA_ASSETS_DIR


def _load_materials() -> dict:
    with open(_MATERIALS_PATH, encoding="utf-8") as f:
        return yaml.safe_load(f)


@lru_cache(maxsize=1)
def _load_panda_template_xml() -> str:
    return _PANDA_MJX_XML.read_text(encoding="utf-8")


def compile_scene_to_mjcf(
    scene: "SceneGraph",
    randomize: bool = False,
    seed: int | None = None,
    panda_meshdir: str | None = None,
) -> str:
    """Compile a validated ``SceneGraph`` into a MuJoCo 3.x XML string."""
    if seed is not None:
        random.seed(seed)

    mat_db = _load_materials()
    panda_root = ET.fromstring(_load_panda_template_xml())

    resolved_meshdir = (
        panda_meshdir
        if panda_meshdir is not None
        else PANDA_ASSETS_DIR.resolve().as_posix()
    )

    root = ET.Element("mujoco", model=f"worldforge_{scene.scene_id}")

    # ── compiler & option ──────────────────────────────────────────────
    ET.SubElement(
        root,
        "compiler",
        angle="radian",
        meshdir=resolved_meshdir,
        autolimits="true",
    )
    ET.SubElement(
        root,
        "option",
        timestep="0.002",
        integrator="implicitfast",
        cone="elliptic",
        impratio="10",
    )

    # ── visual defaults ───────────────────────────────────────────────
    visual = ET.SubElement(root, "visual")
    ET.SubElement(visual, "headlight", diffuse="0.6 0.6 0.6", ambient="0.3 0.3 0.3")

    # ── defaults ──────────────────────────────────────────────────────
    default = ET.SubElement(root, "default")
    ET.SubElement(
        default,
        "geom",
        condim="3",
        solref="0.01 1",
        solimp="0.9 0.95 0.001 0.5 2",
    )
    ET.SubElement(default, "joint", damping="0.5")

    panda_default = panda_root.find("default")
    if panda_default is not None:
        panda_cls = copy.deepcopy(panda_default.find("default"))
        if panda_cls is not None:
            _configure_panda_defaults(panda_cls)
            default.append(panda_cls)

    # ── assets (materials + Franka Panda meshes) ──────────────────────
    asset = ET.SubElement(root, "asset")
    panda_asset = panda_root.find("asset")
    if panda_asset is not None:
        for child in panda_asset:
            asset.append(copy.deepcopy(child))

    used_materials: set[str] = {
        m.get("name", "") for m in asset.findall("material") if m.get("name")
    }
    for obj in scene.objects:
        mat_name = obj.material
        if mat_name in used_materials:
            continue
        used_materials.add(mat_name)
        info = mat_db.get(mat_name, mat_db["plastic"])
        rgba = " ".join(str(c) for c in info["rgba"])
        ET.SubElement(
            asset,
            "material",
            name=mat_name,
            rgba=rgba,
            specular="0.3",
            shininess="0.3",
        )
    ET.SubElement(
        asset,
        "material",
        name="table_mat",
        rgba="0.45 0.35 0.25 1",
        specular="0.1",
        shininess="0.1",
    )
    ET.SubElement(
        asset,
        "material",
        name="target_mat",
        rgba="0.0 1.0 0.0 0.4",
    )

    # ── worldbody ─────────────────────────────────────────────────────
    worldbody = ET.SubElement(root, "worldbody")

    ET.SubElement(
        worldbody,
        "light",
        pos="0 0 2.0",
        dir="0 0 -1",
        diffuse="0.8 0.8 0.8",
        directional="true",
    )

    cam = scene.camera
    ET.SubElement(
        worldbody,
        "camera",
        name="render_cam",
        pos=_v3(cam.pos),
        xyaxes=_camera_xyaxes(cam.pos, cam.lookat),
        fovy=str(cam.fovy),
    )

    ET.SubElement(
        worldbody,
        "geom",
        name="table",
        type="plane",
        pos=f"0 0 {scene.table_z}",
        size="2.5 2.5 0.02",
        material="table_mat",
        condim="4",
        friction="0.6 0.005 0.0001",
    )

    # ── scene objects ─────────────────────────────────────────────────
    obj_map = {o.id: o for o in scene.objects}
    children: dict[str | None, list] = {None: []}
    for o in scene.objects:
        if o.parent_id is not None and o.parent_id not in obj_map:
            raise ValueError(f"Object '{o.id}' references unknown parent_id '{o.parent_id}'")
        children.setdefault(o.parent_id, []).append(o)

    visited_ids: set[str] = set()

    def _add_body(parent_el: ET.Element, obj) -> None:  # noqa: ANN001
        if obj.id in visited_ids:
            raise ValueError(f"Cyclic parent_id hierarchy detected at '{obj.id}'")
        visited_ids.add(obj.id)

        info = mat_db.get(obj.material, mat_db["plastic"])

        if randomize:
            density = random.uniform(*info["density_range"])
            friction_t = random.uniform(*info["sliding_friction_range"])
        else:
            density = sum(info["density_range"]) / 2.0
            friction_t = sum(info["sliding_friction_range"]) / 2.0
        friction = f"{friction_t} 0.005 0.0001"

        body = ET.SubElement(
            parent_el,
            "body",
            name=obj.id,
            pos=_v3(obj.position),
            quat=_v4(obj.quaternion),
        )

        jt = obj.joint
        if obj.is_static or jt.type == "fixed":
            pass
        elif jt.type == "free":
            ET.SubElement(body, "freejoint", name=f"{obj.id}_free")
        else:
            jattrs: dict[str, str] = {
                "name": f"{obj.id}_joint",
                "type": jt.type,
                "axis": _v3(jt.axis),
                "damping": str(jt.damping),
            }
            if jt.range is not None:
                jattrs["range"] = f"{jt.range[0]} {jt.range[1]}"
                jattrs["limited"] = "true"
            ET.SubElement(body, "joint", **jattrs)

        geom_attrs: dict[str, str] = {
            "name": f"{obj.id}_geom",
            "type": obj.primitive,
            "size": " ".join(str(s) for s in obj.size),
            "material": obj.material,
            "density": str(density),
            "friction": friction,
        }
        if getattr(obj, "rgba", None) is not None:
            geom_attrs["rgba"] = " ".join(str(c) for c in obj.rgba)
        elif "blue" in obj.label.lower() and obj.material == "plastic":
            geom_attrs["rgba"] = "0.2 0.45 0.85 1.0"
        elif "yellow" in obj.label.lower():
            geom_attrs["rgba"] = "0.9 0.78 0.15 1.0"

        ET.SubElement(body, "geom", **geom_attrs)

        ET.SubElement(
            body,
            "site",
            name=f"{obj.id}_site",
            pos="0 0 0",
            size="0.005",
            rgba="1 0 0 0.5",
            group="3",
        )

        for child in children.get(obj.id, []):
            _add_body(body, child)

    for obj in children[None]:
        _add_body(worldbody, obj)

    if len(visited_ids) != len(scene.objects):
        unreached = [o.id for o in scene.objects if o.id not in visited_ids]
        raise ValueError(f"Cyclic or disconnected parent_id hierarchy for objects: {unreached}")

    if scene.task.target_position is not None:
        ET.SubElement(
            worldbody,
            "site",
            name="target_site",
            pos=_v3(scene.task.target_position),
            size="0.015",
            rgba="0 1 0 0.6",
            type="sphere",
            group="3",
        )

    # ── Franka Emika Panda 7-DoF arm + Franka Hand ────────────────────
    _build_franka_panda(worldbody, panda_root, scene.table_z)

    # ── actuators (7 arm position + 2 independent finger position) ─────
    _build_panda_actuators(root)

    # ── contact exclusions ────────────────────────────────────────────
    panda_contact = panda_root.find("contact")
    if panda_contact is not None:
        root.append(copy.deepcopy(panda_contact))

    ET.indent(root, space="  ")
    return ET.tostring(root, encoding="unicode", xml_declaration=True)


def _configure_panda_defaults(panda_cls: ET.Element) -> None:
    """Tune Menagerie Franka Panda pad collisions for high-friction tabletop grasping."""
    for dcls in panda_cls.iter("default"):
        if dcls.get("class") == "primitive_collision":
            for child in list(dcls):
                dcls.remove(child)
            pad4 = ET.SubElement(dcls, "default", **{"class": "fingertip_pad_collision_4"})
            ET.SubElement(
                pad4,
                "geom",
                type="box",
                size="0.011 0.004 0.020",
                pos="0 0.004 0.036",
                contype="0",
                conaffinity="1",
                condim="4",
                friction="2.5 0.05 0.01",
                solref="0.008 1",
                solimp="0.95 0.99 0.001 0.5 2",
            )
            for idx in (1, 2, 3):
                dummy = ET.SubElement(dcls, "default", **{"class": f"fingertip_pad_collision_{idx}"})
                ET.SubElement(
                    dummy,
                    "geom",
                    type="box",
                    size="0.001 0.001 0.001",
                    contype="0",
                    conaffinity="0",
                )


def _build_franka_panda(worldbody: ET.Element, panda_root: ET.Element, table_z: float) -> None:
    """Attach the 7-DoF Franka Emika Panda arm behind the tabletop facing -Y."""
    template_wb = panda_root.find("worldbody")
    if template_wb is None:
        raise ValueError("Franka Panda template XML missing <worldbody>")
    template_link0 = template_wb.find("body")
    if template_link0 is None:
        raise ValueError("Franka Panda template XML missing link0 <body>")

    link0 = copy.deepcopy(template_link0)
    link0.set("pos", f"0.0 0.46 {table_z}")
    link0.set("quat", "0.7071068 0 0 -0.7071068")

    for body in link0.iter("body"):
        bname = body.get("name", "")
        if bname != "link0":
            body.set("gravcomp", "1")
        if bname == "hand":
            for geom in body.findall("geom"):
                if geom.get("name") == "hand_capsule":
                    geom.set("type", "box")
                    geom.set("size", "0.025 0.085 0.020")
                    geom.set("pos", "0 0 0.025")
                    geom.set("quat", "1 0 0 0")
                    geom.set("contype", "0")
                    geom.set("conaffinity", "1")
        if bname in ("left_finger", "right_finger"):
            for geom in body.findall("geom"):
                if geom.get("class") == "collision":
                    geom.set("contype", "0")
                    geom.set("conaffinity", "0")

    for jnt in link0.iter("joint"):
        jname = jnt.get("name", "")
        if jname.startswith("joint"):
            idx = int(jname[-1])
            jnt.set("damping", "5" if idx <= 4 else "2")

    for site in link0.iter("site"):
        if site.get("name") == "gripper":
            site.set("name", "ee_site")
            site.set("pos", "0 0 0.092")
            site.set("size", "0.005")
            site.set("group", "3")

    worldbody.append(link0)


def _build_panda_actuators(root: ET.Element) -> None:
    """Add crisp PD position actuators for all 7 arm joints and 2 finger joints."""
    actuator = ET.SubElement(root, "actuator")
    arm_gains = (
        (1, 2500, 90, "-2.8973 2.8973", "-87 87"),
        (2, 2500, 90, "-1.7628 1.7628", "-87 87"),
        (3, 2000, 70, "-2.8973 2.8973", "-87 87"),
        (4, 2000, 70, "-3.0718 -0.0698", "-87 87"),
        (5, 1000, 35, "-2.8973 2.8973", "-20 20"),
        (6, 1000, 35, "-0.0175 3.7525", "-20 20"),
        (7, 1000, 35, "-2.8973 2.8973", "-20 20"),
    )
    for idx, kp, kv, ctrlrange, forcerange in arm_gains:
        ET.SubElement(
            actuator,
            "position",
            name=f"actuator{idx}",
            joint=f"joint{idx}",
            kp=str(kp),
            kv=str(kv),
            ctrlrange=ctrlrange,
            forcerange=forcerange,
        )

    ET.SubElement(
        actuator,
        "position",
        name="finger_actuator_1",
        joint="finger_joint1",
        kp="600",
        kv="20",
        ctrlrange="0 0.04",
        forcerange="-150 150",
    )
    ET.SubElement(
        actuator,
        "position",
        name="finger_actuator_2",
        joint="finger_joint2",
        kp="600",
        kv="20",
        ctrlrange="0 0.04",
        forcerange="-150 150",
    )


def _v3(v: tuple[float, float, float]) -> str:
    return f"{v[0]} {v[1]} {v[2]}"


def _v4(v: tuple[float, float, float, float]) -> str:
    return f"{v[0]} {v[1]} {v[2]} {v[3]}"


def _camera_xyaxes(
    pos: tuple[float, float, float],
    lookat: tuple[float, float, float],
) -> str:
    """Compute MuJoCo ``xyaxes`` from *pos* and *lookat*."""
    fx = lookat[0] - pos[0]
    fy = lookat[1] - pos[1]
    fz = lookat[2] - pos[2]
    norm = math.sqrt(fx * fx + fy * fy + fz * fz) or 1e-8
    fx, fy, fz = fx / norm, fy / norm, fz / norm

    ux, uy, uz = 0.0, 0.0, 1.0

    rx = fy * uz - fz * uy
    ry = fz * ux - fx * uz
    rz = fx * uy - fy * ux
    norm = math.sqrt(rx * rx + ry * ry + rz * rz) or 1e-8
    rx, ry, rz = rx / norm, ry / norm, rz / norm

    tux = ry * fz - rz * fy
    tuy = rz * fx - rx * fz
    tuz = rx * fy - ry * fx

    return f"{rx} {ry} {rz} {tux} {tuy} {tuz}"


class SceneCompiler:
    """Convenience class wrapper around compile_scene_to_mjcf."""

    def __init__(
        self,
        scene: "SceneGraph",
        randomize: bool = False,
        seed: int | None = None,
        panda_meshdir: str | None = None,
    ) -> None:
        self.scene = scene
        self.randomize = randomize
        self.seed = seed
        self.panda_meshdir = panda_meshdir

    def compile(self) -> str:
        """Compile the scene to a MuJoCo 3.x MJCF XML string."""
        return compile_scene_to_mjcf(
            self.scene,
            randomize=self.randomize,
            seed=self.seed,
            panda_meshdir=self.panda_meshdir,
        )
