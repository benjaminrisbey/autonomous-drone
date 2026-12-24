"""Builds the 3D model of the BETAFPV Air65 (Racing, transparent blue) in Blender.

    blender --background --factory-startup --python model/air65.py -- OUT_DIR

writes OUT_DIR/air65.blend, and the two forms that the viewers load, in src/air65/assets:
air65.glb for the browser and air65.npy, a few thousand triangles, for the thousand drones in
Raylib.

All sizes are in mm, from the bottom of the frame up: x forward, y left, z up. Where each came from
is in model/README.md. PUBLISHED sizes are BETAFPV's; the others were measured in its pictures.
"""

import math
import sys
from pathlib import Path

import bmesh
import bpy
import numpy as np
from mathutils import Vector as V
from mathutils.geometry import tessellate_polygon

REPO = Path(__file__).resolve().parent.parent

# PUBLISHED
WHEELBASE = 65.0  # between motors that are opposite each other
DUCT_INSIDE = 34.9  # at the rim
DUCT_WALL, FRAME_HEIGHT = 4.0, 14.5
FC_HOLES = 26.0  # square; also the canopy's
MOTOR_HOLES = 6.6  # circle of the three screws
BELL, MOTOR_HEIGHT, SHAFT, SHAFT_LENGTH = 9.0, 8.55, 1.0, 4.2
PROP = 31.0
CAMERA_WIDE, CAMERA_LONG, CAMERA_TALL, LENS = 11.0, 15.0, 14.0, 10.0
BATTERY = (54.0, 11.0, 6.5)
FC_THICK = 0.8
# CHOSEN within the canopy's 25 to 50 degrees: what the simulator's camera has
CAMERA_TILT = 32.0
# ESTIMATED from the parts' weights and places, with a battery
CENTRE_OF_MASS_Z = 8.5

MOTOR = WHEELBASE / 2 / math.sqrt(2)
POST = FC_HOLES / math.sqrt(2)
HUB_TOP = 1.55
PCB_Z = 10.0

# Colours as sRGB, as they look in the pictures: colour, roughness, metal, alpha, let through
PAINTS = {
    "frame blue": ("#84CAE4", 0.45, 0, 1.0, 0.35),
    "canopy clear": ("#EDF1F3", 0.30, 0, 0.55, 0.72),
    "prop clear": ("#F1F5F8", 0.16, 0, 0.50, 0.70),
    "bell silver": ("#C9CCCF", 0.24, 1, 1.0, 0),
    "motor blue": ("#2F8FD0", 0.30, 0.8, 1.0, 0),
    "copper": ("#B87333", 0.40, 0.9, 1.0, 0),
    "steel": ("#D8D9DB", 0.22, 1, 1.0, 0),
    "board": ("#17181A", 0.45, 0, 1.0, 0),
    "chip": ("#0B0B0D", 0.40, 0, 1.0, 0),
    "gold": ("#D9A441", 0.30, 0.9, 1.0, 0),
    "tan part": ("#A9713F", 0.50, 0, 1.0, 0),
    "white part": ("#ECECEA", 0.45, 0, 1.0, 0),
    "rubber": ("#141416", 0.65, 0, 1.0, 0),
    "camera black": ("#101113", 0.42, 0, 1.0, 0),
    "glass": ("#0C1F2B", 0.04, 0, 1.0, 0),
    "wire black": ("#151517", 0.50, 0, 1.0, 0),
    "wire blue": ("#2F55D4", 0.42, 0, 1.0, 0),
    "wire red": ("#C4222B", 0.42, 0, 1.0, 0),
    "wire yellow": ("#E3C32C", 0.42, 0, 1.0, 0),
    "battery orange": ("#F47A20", 0.38, 0, 1.0, 0),
    "battery black": ("#1A1718", 0.42, 0, 1.0, 0),
}


def linear(code: str) -> tuple[float, float, float]:
    def part(at: int) -> float:
        c = int(code[at : at + 2], 16) / 255
        return c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4

    return part(1), part(3), part(5)


def material(name: str):
    if found := bpy.data.materials.get(name):
        return found
    code, rough, metal, _, through = PAINTS[name]
    made = bpy.data.materials.new(name)
    made.use_nodes = True
    made.diffuse_color = (*linear(code), 1)
    node = made.node_tree.nodes["Principled BSDF"]
    node.inputs["Base Color"].default_value = (*linear(code), 1)
    node.inputs["Roughness"].default_value = rough
    node.inputs["Metallic"].default_value = metal
    node.inputs["Transmission Weight"].default_value = through
    node.inputs["IOR"].default_value = 1.25 if through else 1.5
    return made


# Shapes. Each is (corners in mm, faces), closed unless it says otherwise.


def joined(*shapes):
    corners, faces = [], []
    for some, their in shapes:
        faces += [tuple(i + len(corners) for i in f) for f in their]
        corners += [V(c) for c in some]
    return corners, faces


def moved(shape, by=(0, 0, 0), flip_x=False, flip_y=False):
    corners, faces = shape
    sx, sy = -1 if flip_x else 1, -1 if flip_y else 1
    out = [V((c[0] * sx + by[0], c[1] * sy + by[1], c[2] + by[2])) for c in corners]
    return out, [tuple(reversed(f)) for f in faces] if flip_x != flip_y else faces


def placed(shape, at, forward, up=(0, 0, 1)):
    """Turns a shape so that its x is along `forward`, with its z as near `up` as can be."""
    f = V(forward).normalized()
    left = V(up).cross(f).normalized()
    top = f.cross(left)
    return [V(at) + f * c[0] + left * c[1] + top * c[2] for c in map(V, shape[0])], shape[1]


def turned(profile, sides, at=(0, 0, 0)):
    """A closed loop of (radius, z) spun round z. A radius of 0 closes it at the axis."""
    corners, rings = [], []
    for r, z in profile:
        if r < 1e-6:
            rings.append([len(corners)] * sides)
            corners.append(V((at[0], at[1], at[2] + z)))
        else:
            rings.append(list(range(len(corners), len(corners) + sides)))
            for k in range(sides):
                a = 2 * math.pi * k / sides
                corners.append(V((at[0] + r * math.cos(a), at[1] + r * math.sin(a), at[2] + z)))
    faces = []
    for low, high in zip(rings, rings[1:] + rings[:1], strict=True):
        if low[0] == low[-1] and high[0] == high[-1]:
            continue
        for k in range(sides):
            m = (k + 1) % sides
            face = list(dict.fromkeys((low[k], low[m], high[m], high[k])))
            faces.append(tuple(face))
    return corners, faces


def cylinder(r, z0, z1, sides, at=(0, 0, 0)):
    return turned([(0, z0), (r, z0), (r, z1), (0, z1)], sides, at)


def box(x, y, z, at=(0, 0, 0)):
    corners = [
        V((at[0] + a * x / 2, at[1] + b * y / 2, at[2] + c * z / 2))
        for a in (-1, 1)
        for b in (-1, 1)
        for c in (-1, 1)
    ]
    faces = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    return corners, faces


def plate(outline, z0, z1, holes=()):
    """A flat outline (counterclockwise from above) with holes, given a thickness."""
    loops = [[V((x, y, 0)) for x, y in loop] for loop in (outline, *holes)]
    flat = [p for loop in loops for p in loop]
    n = len(flat)
    corners = [V((p.x, p.y, z)) for z in (z0, z1) for p in flat]
    faces = []
    for a, b, c in tessellate_polygon(loops):
        pa, pb, pc = flat[a], flat[b], flat[c]
        if (pb - pa).cross(pc - pa).z < 0:
            faces += [(a + n, c + n, b + n), (b, c, a)]
        else:
            faces += [(a + n, b + n, c + n), (c, b, a)]
    start = 0
    for number, loop in enumerate(loops):
        for k in range(len(loop)):
            a, b = start + k, start + (k + 1) % len(loop)
            faces.append((a, b, b + n, a + n) if number == 0 else (b, a, a + n, b + n))
        start += len(loop)
    return corners, faces


def circle(r, sides, x=0.0, y=0.0):
    angles = [2 * math.pi * k / sides for k in range(sides)]
    return [(x + r * math.cos(a), y + r * math.sin(a)) for a in angles]


def beam(path, wide, tall, side=None):
    """A bar of rectangular section along a path. `side` is the way its width points; by default
    level and square to the path. `wide` and `tall` may be one number or one for each point."""
    path = [V(p) for p in path]
    n = len(path)
    wide = [wide] * n if isinstance(wide, int | float) else wide
    tall = [tall] * n if isinstance(tall, int | float) else tall
    corners = []
    for i, p in enumerate(path):
        way = (path[min(i + 1, n - 1)] - path[max(i - 1, 0)]).normalized()
        across = V(side) if side else V((0, 0, 1)).cross(way)
        across = (across - way * across.dot(way)).normalized()
        up = way.cross(across)
        for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
            corners.append(p + across * (a * wide[i] / 2) + up * (b * tall[i] / 2))
    faces = [(3, 2, 1, 0), tuple(4 * (n - 1) + k for k in range(4))]
    for i in range(n - 1):
        for k in range(4):
            m = (k + 1) % 4
            faces.append((4 * i + k, 4 * i + m, 4 * i + 4 + m, 4 * i + 4 + k))
    return corners, faces


def smooth(points, per):
    """More points on a smooth curve through these (Catmull-Rom)."""
    p = [V(q) for q in points]
    p = [2 * p[0] - p[1], *p, 2 * p[-1] - p[-2]]
    out = []
    for i in range(1, len(p) - 2):
        a, b, c, d = p[i - 1 : i + 3]
        for k in range(per):
            t = k / per
            out.append(
                0.5
                * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t * t
                   + (3 * b - a - 3 * c + d) * t**3)
            )  # fmt: skip
    return [*out, p[-2]]


def cord(points, r, sides):
    """A round wire. `r` is one number, or one for each point."""
    points = [V(p) for p in points]
    n = len(points)
    r = [r] * n if isinstance(r, int | float) else r
    corners, last = [], None
    for i, p in enumerate(points):
        way = (points[min(i + 1, n - 1)] - points[max(i - 1, 0)]).normalized()
        if last is None:
            last = way.orthogonal()
        last = (last - way * last.dot(way)).normalized()
        other = way.cross(last)
        for k in range(sides):
            a = 2 * math.pi * k / sides
            corners.append(p + (last * math.cos(a) + other * math.sin(a)) * r[i])
    faces = [tuple(reversed(range(sides))), tuple(range((n - 1) * sides, n * sides))]
    for i in range(n - 1):
        for k in range(sides):
            m = (k + 1) % sides
            faces.append((i * sides + k, i * sides + m, (i + 1) * sides + m, (i + 1) * sides + k))
    return corners, faces


def sheet(rows, thick, gaps=()):
    """A bent sheet through rows of points, `thick` mm, without the cells in `gaps`."""
    rows = [[V(p) for p in row] for row in rows]
    n, m = len(rows), len(rows[0])
    top, bottom = [], []
    for i in range(n):
        for j in range(m):
            along = rows[min(i + 1, n - 1)][j] - rows[max(i - 1, 0)][j]
            across = rows[i][min(j + 1, m - 1)] - rows[i][max(j - 1, 0)]
            normal = along.cross(across).normalized() * (thick / 2)
            top.append(rows[i][j] + normal)
            bottom.append(rows[i][j] - normal)
    kept = {(i, j) for i in range(n - 1) for j in range(m - 1)} - set(gaps)
    size, faces = n * m, []
    for i, j in kept:
        a, b, c, d = i * m + j, (i + 1) * m + j, (i + 1) * m + j + 1, i * m + j + 1
        faces += [(a, b, c, d), (d + size, c + size, b + size, a + size)]
        for (p, q), other in (
            ((a, b), (i, j - 1)),
            ((b, c), (i + 1, j)),
            ((c, d), (i, j + 1)),
            ((d, a), (i - 1, j)),
        ):
            if other not in kept:
                faces.append((q, p, p + size, q + size))
    return top + bottom, faces


class Builder:
    """Puts named, painted objects in a collection. `fine` is 2 in full, 1 for the browser and 0
    for the thousand drones."""

    def __init__(self, name: str, fine: int):
        self.fine = fine
        self.collection = bpy.data.collections.new(name)
        bpy.context.scene.collection.children.link(self.collection)
        self.root = bpy.data.objects.new(name, None)
        self.root.empty_display_size = 0.01
        self.collection.objects.link(self.root)

    def pick(self, low, middle, high):
        return (low, middle, high)[self.fine]

    def add(self, name, shape, paint, at=None, bevel=0.0, sharp=35.0, rounder=0):
        """`at` is the object's own middle, for what must turn."""
        middle = V(at or (0, 0, 0))
        lift = V((0, 0, CENTRE_OF_MASS_Z))
        mesh = bpy.data.meshes.new(name)
        mesh.from_pydata([(V(c) - middle) / 1000 for c in shape[0]], [], shape[1])
        work = bmesh.new()
        work.from_mesh(mesh)
        bmesh.ops.remove_doubles(work, verts=work.verts, dist=1e-7)
        loose = [v for v in work.verts if not v.link_faces]
        bmesh.ops.delete(work, geom=loose, context="VERTS")
        bmesh.ops.recalc_face_normals(work, faces=work.faces)
        work.to_mesh(mesh)
        work.free()
        thing = bpy.data.objects.new(name, mesh)
        self.collection.objects.link(thing)
        thing.parent = self.root
        thing.location = (middle - lift) / 1000 if at else -lift / 1000
        mesh.materials.append(material(paint))
        if rounder and self.fine:
            more = thing.modifiers.new("Rounder", "SUBSURF")
            more.levels = more.render_levels = min(rounder, self.fine)
        if bevel and self.fine == 2:
            edge = thing.modifiers.new("Soft edges", "BEVEL")
            edge.width, edge.segments, edge.limit_method = bevel / 1000, 2, "ANGLE"
            edge.angle_limit = math.radians(40)
        self._shade(thing, sharp)
        return thing

    @staticmethod
    def _shade(thing, sharp):
        mesh = thing.data
        mesh.shade_smooth()
        mesh.set_sharp_from_angle(angle=math.radians(sharp))

    def weld(self, name, shapes, paint, bevel=0.0):
        """One solid out of overlapping ones, so that clear plastic has no walls inside."""
        if self.fine == 0:
            return self.add(name, joined(*shapes), paint)
        first, *rest = [self.add(f"{name} {i}", s, paint) for i, s in enumerate(shapes)]
        for other in rest:
            step = first.modifiers.new("Weld", "BOOLEAN")
            step.operation, step.solver, step.object = "UNION", "MANIFOLD", other
        bpy.context.view_layer.update()
        seen = first.evaluated_get(bpy.context.evaluated_depsgraph_get())
        mesh = bpy.data.meshes.new_from_object(seen)
        first.modifiers.clear()
        first.data, first.name = mesh, name
        for other in rest:
            bpy.data.objects.remove(other)
        if bevel and self.fine == 2:
            edge = first.modifiers.new("Soft edges", "BEVEL")
            edge.width, edge.segments, edge.limit_method = bevel / 1000, 1, "ANGLE"
            edge.angle_limit = math.radians(50)
            edge.use_clamp_overlap = True
        self._shade(first, 38)
        return first


CORNERS = [(a, b) for a in (1, -1) for b in (1, -1)]  # front or rear, left or right


# The frame.

# A spoke, on the rear right motor: where it leaves the hub's lobe, and where it meets the ring.
LOBES = [(-102.9, -147.3), (-26.5, 17.6), (92.0, 137.0)]  # the pairs' ends, degrees, y round to x
LOBE_AT = [-130.0, -6.0, 119.0]
SPOKE_STARTS = [((-2.8, -5.4), (-4.4, -4.7)), ((5.8, -1.6), (6.1, 0.3)), ((-1.9, 5.4), (-3.2, 4.9))]
# The spoke's underside: distance from the motor, and height
SPOKE_UNDER = [(7.3, 0.0), (9.4, 0.35), (11.2, 1.1), (13.0, 2.4), (14.6, 4.3), (15.8, 6.7),
               (16.6, 9.2), (17.0, 11.2), (17.35, 13.2)]  # fmt: skip


def rim_profile():
    inside = DUCT_INSIDE / 2
    top, low = FRAME_HEIGHT, FRAME_HEIGHT - DUCT_WALL
    outer = [(inside + 0.5, top), (inside + 0.48, top - 0.5), (inside + 0.1, top - 1.6),
             (inside - 0.3, top - 2.9), (inside - 0.6, low)]  # fmt: skip
    inner = [(inside - 1.25, low), (inside - 0.9, top - 2.9), (inside - 0.47, top - 1.6),
             (inside - 0.08, top - 0.5), (inside, top)]  # fmt: skip
    return outer + inner


def hub(b):
    """The motor's mount and its six spokes, with the motor's axis at 0, for the rear right."""
    parts, sides = [], b.pick(6, 12, 24)
    reach = MOTOR_HOLES / 2
    if b.fine == 0:
        parts.append(cylinder(4.4, 0, HUB_TOP, 6))
    else:
        outline = []
        for centre in LOBE_AT:
            a = math.radians(centre)
            for k in range(9):
                t = a + math.radians(-80 + 20 * k)
                outline.append((reach * math.cos(a) + 2.25 * math.cos(t),
                                reach * math.sin(a) + 2.25 * math.sin(t)))  # fmt: skip
            gap = math.radians(centre + 62)
            outline.append((3.35 * math.cos(gap), 3.35 * math.sin(gap)))
        holes = [circle(1.95, sides)]
        for centre in LOBE_AT:
            a = math.radians(centre)
            holes.append(circle(0.75, sides // 2, reach * math.cos(a), reach * math.sin(a)))
            lip = []
            for k in range(8):  # the slot that holds the motor's foot
                t = a + math.radians(-85 + 170 * k / 7)
                lip.append((reach * math.cos(a) + 1.85 * math.cos(t),
                            reach * math.sin(a) + 1.85 * math.sin(t), 1.8))  # fmt: skip
            parts.append(beam(lip, 0.5, 1.2))
        parts.insert(0, plate(outline, 0, HUB_TOP, holes))
    under = SPOKE_UNDER if b.fine == 2 else SPOKE_UNDER[::2] if b.fine else SPOKE_UNDER[4::4]
    for lobe, ends, starts in zip(LOBE_AT, LOBES, SPOKE_STARTS, strict=True):
        a = math.radians(lobe)
        for end, start in zip(ends, starts, strict=True):
            e = V((math.cos(math.radians(end)), math.sin(math.radians(end)), 0))
            s = V((*start, 0))
            path = [V((4.4 * math.cos(a), 4.4 * math.sin(a), 0.7)), s + V((0, 0, 0.65))]
            for r, low in under:
                t = (r - s.length) / (16.2 - s.length)
                p = s.lerp(e * 16.2, t) if t < 1 else e * r
                # The bar's middle is half its thickness inside its underside.
                steep = min(1.0, low / 9.0)
                path.append(V((p.x, p.y, 0)) + V((0, 0, low + 0.6 * (1 - steep)))
                            - e * (0.45 * steep))  # fmt: skip
            tall = [1.3, 1.25] + [1.2 - 0.35 * min(1, low / 9) for _, low in under]
            level = V((0, 0, 1)).cross((e * 16.2 - s).normalized())
            wide = [3.4, 1.7] + [1.0] * len(under)
            parts.append(beam(path, wide, tall, side=level))
    # In the picture that these were measured in, x ran left and y forward.
    return [([V((c.y, c.x, c.z)) for c in some], [tuple(reversed(f)) for f in faces])
            for some, faces in parts]  # fmt: skip


def frame(b):
    parts = []
    sides = b.pick(12, 48, 96)
    one = hub(b)
    for fx, ly in CORNERS:
        at = (fx * MOTOR, ly * MOTOR, 0)
        if b.fine:
            parts.append(turned(rim_profile(), sides, at))
        else:
            r, low = DUCT_INSIDE / 2, FRAME_HEIGHT - DUCT_WALL
            parts.append(turned([(r + 0.5, FRAME_HEIGHT), (r - 0.6, low), (r - 1.2, low),
                                 (r - 0.2, FRAME_HEIGHT)], sides, at))  # fmt: skip
        parts += [moved(p, at, flip_x=fx > 0, flip_y=ly > 0) for p in one]

    ring_low = FRAME_HEIGHT - DUCT_WALL
    middle = FRAME_HEIGHT - DUCT_WALL / 2
    per = b.pick(1, 3, 6)
    front = smooth([(24.9, -6.3, middle), (25.8, -3, middle), (26.0, 0, middle),
                    (25.8, 3, middle), (24.9, 6.3, middle)], per)  # fmt: skip
    parts.append(beam(front, 0.95, DUCT_WALL - 0.3))
    wave = [(-6.3, -23.3), (-4.2, -23.75), (-2.6, -24.3), (-0.5, -24.4), (2.1, -24.0),
            (3.6, -23.75), (6.3, -23.7)]  # fmt: skip
    for sign in (1, -1):
        parts.append(
            beam(smooth([(x, sign * y, middle) for x, y in wave], per), 0.95, DUCT_WALL - 0.3)
        )
    # The slanting guard at the back, over the battery's lead
    parts.append(beam([(-25.1, -6.4, 13.4), (-25.1, 6.4, 13.4)], 1.0, 1.8))
    rows = []
    for x, z, half in (
        (-25.0, 13.6, 6.1),
        (-26.7, 11.9, 4.5),
        (-28.5, 10.2, 2.7),
        (-30.2, 8.8, 1.0),
    ):
        rows.append([(x, half * k, z) for k in (-1, -0.5, 0, 0.5, 1)])
    parts.append(sheet(rows, 0.8))
    # The four posts under the flight controller
    for sx, sy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
        x, y = sx * POST, sy * POST
        away = V((sy, sx, 0)) * 7.1
        parts.append(beam([V((x, y, 9.8)) - away, V((x, y, 9.8)) + away], 0.9, 2.2))
        turn = math.atan2(sy, sx)  # a half round outside the bar, and a boss under the hole
        half = [
            turn - math.pi / 2 + math.pi * k / b.pick(3, 8, 16) for k in range(b.pick(4, 9, 17))
        ]
        pad = [(x + 2.85 * math.cos(a), y + 2.85 * math.sin(a)) for a in half]
        parts.append(plate(pad, 7.9, 9.1))
        parts.append(cylinder(1.9, 7.8, 9.15, b.pick(6, 16, 28), (x, y, 0)))
    # The battery's tray
    tray_half = 6.25
    for sign in (1, -1):
        rail = [(-14.9, 7.9, ring_low + 0.3), (-13.4, 6.7, 9.9), (-11.6, tray_half, 9.0),
                (-9.2, tray_half, 8.4), (-7.0, tray_half, 3.6), (-5.2, tray_half, 1.5),
                (-0.7, tray_half, 1.1), (3.8, tray_half, 1.5), (5.6, tray_half, 3.6),
                (7.6, tray_half, 8.4), (10.6, tray_half, 9.0), (13.2, 6.7, 9.9),
                (14.9, 7.9, ring_low + 0.3)]  # fmt: skip
        parts.append(beam([(x, sign * y, z) for x, y, z in rail], 0.9, 1.5))
    for x, long, z in ((8.6, 1.9, 8.55), (-10.2, 2.4, 8.65), (4.1, 3.0, 1.05), (-5.5, 3.0, 1.05)):
        parts.append(box(long, 2 * tray_half + 0.4, 0.75, (x, 0, z)))
    return b.weld("Frame", parts, "frame blue", bevel=0.12)


# Motors and propellers.


def motors(b):
    sides = b.pick(8, 24, 48)
    r, bottom = BELL / 2, HUB_TOP
    for fx, ly in CORNERS:
        where = f"{'front' if fx > 0 else 'rear'} {'left' if ly > 0 else 'right'}"
        at = (fx * MOTOR, ly * MOTOR, bottom)
        if b.fine == 0:
            b.add(f"Motor {where}", cylinder(r, 2.7, 7.6, sides, at), "bell silver")
            continue
        top = MOTOR_HEIGHT
        wall = [(r, 2.95), (r, top - 1.65), (r - 0.25, top - 1.4), (r - 0.75, top - 1.35),
                (r - 0.75, 2.95)]  # fmt: skip
        b.add(f"Bell {where}", turned(wall, sides, at), "bell silver")
        cap = [cylinder(1.5, top - 1.5, top, sides // 2, at)]
        for k in range(5):  # the bell's top is five arms
            a = 2 * math.pi * k / 5
            d = V((math.cos(a), math.sin(a), 0))
            low, high = V(at) + V((0, 0, top - 1.55)), V(at) + V((0, 0, top - 0.45))
            cap.append(beam([high + d * 1.2, high.lerp(low, 0.35) + d * 2.6, low + d * 3.95],
                            [1.3, 1.2, 1.9], 0.7))  # fmt: skip
        b.add(f"Bell top {where}", joined(*cap), "motor blue")
        b.add(f"Shaft {where}", cylinder(SHAFT / 2, top - 0.5, top + SHAFT_LENGTH, 12, at), "steel")
        base = [cylinder(1.75, 0, 3.4, sides // 2, at)]
        if b.fine:
            for k, centre in enumerate(LOBE_AT):
                a = math.radians(centre)
                x, y = math.sin(a) * MOTOR_HOLES / 2, math.cos(a) * MOTOR_HOLES / 2
                x, y = (-x if fx > 0 else x), (-y if ly > 0 else y)
                foot = V(at) + V((0, 0, 0.45))
                base.append(beam([foot, foot + V((x, y, 0)) * 1.32], [3.4, 2.4], 0.9))
                head = (at[0] + x, at[1] + y, 0)
                b.add(f"Motor screw {where} {k + 1}", cylinder(1.05, -0.35, 0.35, 12, head),
                      "steel")  # fmt: skip
        b.add(f"Motor base {where}", joined(*base), "motor blue")
        core = [cylinder(1.6, 2.2, top - 1.7, 12, at)]
        for k in range(9):
            a = 2 * math.pi * k / 9
            core.append(placed(box(1.9, 0.85, 2.3), V(at) + V((2.45 * math.cos(a),
                        2.45 * math.sin(a), 4.6)), (math.cos(a), math.sin(a), 0)))  # fmt: skip
        b.add(f"Windings {where}", joined(*core), "copper")
        b.add(f"Motor board {where}", cylinder(3.3, 1.55, 2.05, sides // 2, at), "chip")


# Half of a blade's outline, looking down on it, for a propeller that turns counterclockwise:
# distance from the middle, then the leading and the trailing edge
BLADE = [(1.9, -1.9, 1.2), (3.5, -4.2, 1.15), (5.3, -5.0, 1.15), (7.2, -5.3, 1.2),
         (9.1, -5.1, 1.4), (10.9, -4.6, 1.6), (12.8, -3.7, 1.9), (14.2, -3.0, 2.1),
         (PROP / 2, -2.4, 2.25)]  # fmt: skip


def propeller(b, clockwise):
    """Around its own shaft, at the height of the blades' middle."""
    sides = b.pick(6, 16, 32)
    out = []
    if b.fine:
        ring = [(2.6, -1.7), (2.6, -1.2), (2.25, 0.9), (1.9, 1.7), (0.5, 1.7), (0.5, -1.7)]
        out.append(turned(ring, sides))
    else:
        out.append(cylinder(2.3, -1.7, 1.7, sides))
    outline = BLADE if b.fine else [BLADE[i] for i in (0, 3, 6, 8)]
    across = b.pick(1, 4, 8)
    for blade in range(3):
        angle = 2 * math.pi * blade / 3
        rows = []
        for r, lead, trail in outline:
            # A 1.9-inch pitch, flattened as the hub is only 3.4 mm tall
            slope = 0.55 * 48.26 / (2 * math.pi * max(r, 4.5))
            row = []
            for j in range(across + 1):
                t = j / across
                side = lead + (trail - lead) * t
                reach = math.sqrt(r * r - side * side) if r > 12 else r
                hump = 0.35 * math.sin(math.pi * t) if across > 1 else 0
                z = -slope * (side - (lead + trail) / 2) + hump
                x, y = side, reach
                row.append((x * math.cos(angle) - y * math.sin(angle),
                            x * math.sin(angle) + y * math.cos(angle), z))  # fmt: skip
            rows.append(row)
        out.append(sheet(rows, b.pick(0.3, 0.4, 0.45)))
    shape = joined(*out)
    return moved(shape, flip_x=True) if clockwise else shape


def propellers(b):
    height = HUB_TOP + MOTOR_HEIGHT + 0.7 + 1.7
    for fx, ly in CORNERS:
        where = f"{'front' if fx > 0 else 'rear'} {'left' if ly > 0 else 'right'}"
        at = (fx * MOTOR, ly * MOTOR, height)
        # As in BETAFPV's pictures: the front left one turns counterclockwise.
        shape = moved(propeller(b, clockwise=fx * ly < 0), at)
        b.add(f"Propeller {where}", shape, "prop clear", at=at, sharp=50)


# Electronics.

BOARD_CORNER = [(20.4, 0.0), (20.2, 1.0), (19.3, 1.8), (17.0, 2.6), (14.7, 4.2), (11.5, 7.0)]


def board_outline():
    quarter = [*BOARD_CORNER, *[(y, x) for x, y in reversed(BOARD_CORNER[1:])]]
    out = []
    for k in range(4):
        c, s = [(1, 0), (0, 1), (-1, 0), (0, -1)][k]
        out += [(c * x - s * y, s * x + c * y) for x, y in quarter]
    return out


def electronics(b):
    top = PCB_Z + FC_THICK
    posts = ((POST, 0), (-POST, 0), (0, POST), (0, -POST))
    if b.fine == 0:
        b.add("Flight controller", plate([(19, 0), (9, 9), (0, 19), (-9, 9), (-19, 0), (-9, -9),
              (0, -19), (9, -9)], PCB_Z, top), "board")  # fmt: skip
        return
    holes = [circle(1.6, 12, x, y) for x, y in posts]
    b.add("Flight controller", plate(board_outline(), PCB_Z, top, holes), "board")
    for name, (x, y) in zip(("front", "rear", "left", "right"), posts, strict=True):
        ring = [(2.3, 9.0), (2.3, 9.9), (1.6, 10.0), (1.6, 10.9), (2.3, 11.0), (2.3, 11.9),
                (0.8, 12.0), (0.8, 9.0)]  # fmt: skip
        b.add(f"Grommet {name}", turned(ring, b.pick(6, 14, 24), (x, y, 0)), "rubber")
        head = [(0, 12.9), (1.5, 12.9), (1.55, 13.25), (1.2, 13.65), (0.35, 13.75), (0.3, 13.45),
                (0, 13.45)]  # fmt: skip
        b.add(f"Canopy screw {name}", joined(turned(head, 20, (x, y, 0)),
              cylinder(0.65, 8.2, 13.0, 8, (x, y, 0))), "steel")  # fmt: skip

    # The biggest parts are where BETAFPV's picture shows them; the smallest only look like it.
    chips = [(-0.5, -8.0, 4.0, 4.0, 0.9), (-6.7, -6.8, 4.4, 4.4, 0.9), (6.8, -6.0, 3.6, 3.6, 0.8),
             (1.5, 0.5, 5.4, 5.4, 0.9), (-9.6, 1.6, 3.0, 2.6, 0.8), (6.2, 6.4, 2.6, 2.6, 0.7),
             (-12.0, -1.8, 2.4, 2.4, 0.7)]  # fmt: skip
    b.add("Chips", joined(*[box(w, d, h, (x, y, top + h / 2)) for x, y, w, d, h in chips]),
          "chip", bevel=0.1)  # fmt: skip
    under = [(5.5, 0, 4.2, 5.0, 0.8), (-0.6, 0, 3.4, 5.6, 0.8), (3.5, 10.5, 2.6, 2.6, 0.7),
             (-3.5, 10.5, 2.6, 2.6, 0.7), (3.5, -10.5, 2.6, 2.6, 0.7),
             (-3.5, -10.5, 2.6, 2.6, 0.7)]  # fmt: skip
    b.add("Chips under", joined(*[box(w, d, h, (x, y, PCB_Z - h / 2)) for x, y, w, d, h in under]),
          "chip")  # fmt: skip
    b.add("Crystal", box(2.0, 1.6, 0.6, (9.6, 1.8, top + 0.3)), "gold", bevel=0.1)
    b.add("Coil", box(2.6, 2.4, 1.2, (-2.4, 9.6, top + 0.6)), "tan part", bevel=0.1)
    rng = np.random.default_rng(65)
    kinds = {"tan part": [], "white part": [], "gold": []}
    tries = 0
    while sum(map(len, kinds.values())) < b.pick(0, 26, 90) and tries < 4000:
        tries += 1
        x, y = rng.uniform(-15, 15, 2)
        if abs(x) + abs(y) > 16.2:
            continue
        if any(abs(x - c[0]) < c[2] / 2 + 0.7 and abs(y - c[1]) < c[3] / 2 + 0.7
               for c in [*chips, (9.6, 1.8, 2, 1.6), (-2.4, 9.6, 2.6, 2.4)]):  # fmt: skip
            continue
        long, wide = (1.1, 0.6) if rng.random() < 0.5 else (0.6, 1.1)
        kind = ("tan part", "white part", "gold")[rng.choice(3, p=(0.5, 0.2, 0.3))]
        tall = 0.12 if kind == "gold" else 0.5
        kinds[kind].append(box(long, wide, tall, (x, y, top + tall / 2)))
    for kind, some in kinds.items():
        b.add(f"Small parts, {kind}", joined(*some), kind)
    pads = []
    for sx, sy in CORNERS:
        for k in range(3):
            at = (sx * (6.7 - 1.35 * k), sy * (11.9 + 1.3 * k), PCB_Z + FC_THICK / 2)
            pads.append(box(1.3, 1.3, FC_THICK + 0.1, at))
    b.add("Motor pads", joined(*pads), "gold")
    b.add("Red wire on the board", cord([(9.5, 6.6, top + 0.3), (9.3, 6.6, top + 0.8),
          (-5.6, 6.6, top + 0.8), (-5.8, 6.6, top + 0.3)], 0.28, 6), "wire red")  # fmt: skip


def wiring(b):
    if b.fine == 0:
        return
    per, sides = b.pick(1, 4, 8), b.pick(4, 6, 10)
    wires, plugs = [], []
    for sx, sy in CORNERS:
        out = V((sx * MOTOR, sy * MOTOR, 0))
        # The lead leaves the motor inward, a little toward the drone's side.
        way = V((-0.86 * sx, -0.5 * sy, 0)).normalized()
        across = V((0, 0, 1)).cross(way)
        plugs.append(placed(box(3.6, 3.9, 1.5), out + way * 5.0 + V((0, 0, 3.4)), way))
        for k in range(3):
            shift = (1 - k) * 1.15 * sx * sy
            end = V((sx * (6.7 - 1.35 * k), sy * (11.9 + 1.3 * k), PCB_Z + 0.2))
            start = out + way * 6.6 + across * shift + V((0, 0, 3.4))
            wires.append(
                cord(
                    smooth(
                        [
                            start,
                            start + way * 2.6 + V((0, 0, 0.3)),
                            end + V((sx * 2.3, sy * 2.6, -2.6)),
                            end,
                        ],
                        per,
                    ),
                    0.5,
                    sides,
                )
            )
    b.add("Motor plugs", joined(*plugs), "wire black", bevel=0.25)
    b.add("Motor wires", joined(*wires), "wire black")
    for name, side in (("wire blue", 0.0), ("white part", -1.7)):
        path = [
            (-9.4, 9.6 + side, PCB_Z + 1.2),
            (-12.6, 8.6 + side, PCB_Z + 1.2),
            (-18.0, 5.0 + side, PCB_Z - 1.0),
            (-24.5, 2.6 + side, 10.4),
            (-31.0, 1.4 + side, 9.8),
            (-34.6, 1.0 + side, 9.0),
            (-36.2, 0.9 + side, 7.4),
        ]
        b.add(f"Battery lead, {name}", cord(smooth(path, per), 0.75, sides), name)


def battery(b):
    long, wide, tall = BATTERY
    front, z = 23.0, 1.45 + tall / 2
    cap = 5.0
    body = front - (long - cap) / 2
    b.add("Battery", box(long - cap, wide, tall, (body, 0, z)), "battery orange", bevel=0.8)
    b.add("Battery cap", box(cap, wide + 0.1, tall + 0.1, (front - long + cap / 2, 0, z)),
          "battery black", bevel=0.4)  # fmt: skip
    if b.fine:
        # The black part of the label: cracks of lava, simply
        rng, flakes = np.random.default_rng(1), []
        for face in (1, -1):
            for k in range(b.pick(0, 6, 15)):
                x = front - 17 - (long - cap - 20) * (k + 0.5) / b.pick(1, 6, 15)
                y = rng.uniform(-2.4, 2.4)
                blob = [(x + rng.uniform(0.75, 1.15) * 1.7 * math.cos(a),
                         y + rng.uniform(0.8, 1.2) * 2.4 * math.sin(a))
                        for a in np.linspace(0, 2 * math.pi, 7, endpoint=False)]  # fmt: skip
                level = z + face * (tall / 2 + 0.02)
                flakes.append(plate(blob, level - 0.02, level + 0.02))
            for k in range(3):
                x, level = front - 2.2 - 2.2 * k, z + face * (tall / 2 + 0.02)
                flakes.append(plate([(x, -4.4), (x + 1.1, -4.4), (x - 0.4, -0.6), (x - 1.5, -0.6)],
                                    level - 0.02, level + 0.02))  # fmt: skip
        b.add("Battery label", joined(*flakes), "battery black")
        rear = front - long
        b.add("Battery socket", box(3.6, 5.4, 4.0, (rear - 1.6, 0, z)), "white part", bevel=0.4)
        b.add("Battery plug", box(4.6, 7.0, 6.4, (rear - 5.4, 0, z + 0.4)), "white part", bevel=0.7)


# The camera, its canopy and the antenna.

TILT = math.radians(CAMERA_TILT)
LOOK = V((math.cos(TILT), 0, math.sin(TILT)))
CAMERA_BACK = V((6.0, 0, 21.9))  # the middle of the back of its board


def along(s, side=0.0, up=0.0):
    return CAMERA_BACK + LOOK * s + V((0, side, 0)) + V((-LOOK.z, 0, LOOK.x)) * up


def on_axis(profile, sides):
    """A profile of (radius, distance along the camera's axis), spun round that axis."""
    corners, faces = turned(profile, sides)
    return [along(c.z, c.x, c.y) for c in corners], faces


def camera(b):
    r, sides = LENS / 2, b.pick(8, 24, 48)
    if b.fine == 0:
        b.add(
            "Camera", on_axis([(0, 0), (4.6, 0), (r, 9), (r, 15), (0, 15)], sides), "camera black"
        )
        b.add("Lens", on_axis([(0, 15.05), (3.0, 15.05), (0, 15.3)], 6), "glass")
        return
    long = CAMERA_LONG
    barrel = [(3.6, 7.0), (3.6, 9.4), (r - 0.4, 9.6), (r, 10.0), (r, long - 0.3), (r - 0.3, long),
              (r - 0.8, long), (3.3, long - 1.6), (3.3, 7.0)]  # fmt: skip
    b.add("Lens barrel", on_axis(barrel, sides), "camera black")
    glass = [(0, 8.0), (3.3, 8.0), (3.3, long - 1.6), (2.6, long - 1.1), (1.4, long - 0.75),
             (0, long - 0.65)]  # fmt: skip
    b.add("Lens", on_axis(glass, sides), "glass", sharp=60)
    b.add("Camera body", placed(box(6.0, 8.5, 8.5), along(4.2), LOOK), "camera black", bevel=0.3)
    b.add("Camera board", placed(box(0.9, CAMERA_WIDE, CAMERA_TALL), along(1.0), LOOK), "board")
    parts = [
        placed(box(0.6, w, h), along(0.3, y, u), LOOK)
        for y, u, w, h in ((-2.5, 3, 3, 3), (2.4, 2.4, 2.4, 3.4), (0, -2.6, 5, 2.6))
    ]
    b.add("Camera chips", joined(*parts), "chip")
    edge = [placed(box(0.35, CAMERA_WIDE + 0.06, CAMERA_TALL + 0.06), along(1.0), LOOK)]
    b.add("Camera board edge", joined(*edge), "gold")
    for k, name in enumerate(("wire red", "wire yellow", "wire black")):
        y = 1.6 * (k - 1)
        path = [along(0.3, y, -5.8), along(-1.6, y, -6.3), (3.0 - k, -2.0 + y, 13.6),
                (4.6, -4.4 + y / 2, PCB_Z + 1.1)]  # fmt: skip
        b.add(f"Camera {name}", cord(smooth(path, b.pick(1, 3, 6)), 0.35, 6), name)


def ribbon(points, widths, facing, across, per):
    """Rows of points for a sheet: along a curve, `widths` wide, with its flat side to `facing`."""
    path = smooth(points, per)
    n = len(path)
    rows = []
    for i, p in enumerate(path):
        t = i / (n - 1) * (len(points) - 1)
        k = min(int(t), len(points) - 2)
        wide = widths[k] + (widths[k + 1] - widths[k]) * (t - k)
        way = (path[min(i + 1, n - 1)] - path[max(i - 1, 0)]).normalized()
        side = way.cross(V(facing(p))).normalized()
        rows.append([p + side * (wide * (j / across - 0.5)) for j in range(across + 1)])
    return rows


HOOP = V((3.5, 0, 22.0))  # the middle of the canopy's hoop, seen from the side
TAB_TOP = 12.45

ARM = [(-1.9, 18.4, TAB_TOP), (0.6, 18.35, TAB_TOP), (4.2, 17.4, 12.9), (8.0, 15.0, 15.2),
       (11.0, 12.1, 18.6), (12.6, 9.4, 22.3), (12.6, 7.2, 26.0), (10.9, 5.6, 29.4),
       (7.6, 4.6, 31.9)]  # fmt: skip
SPINE = [(8.8, 0, 31.9), (5.4, 0, 33.0), (1.6, 0, 32.7), (-1.8, 0, 30.9), (-5.0, 0, 27.6),
         (-7.6, 0, 23.4), (-10.2, 0, 18.4), (-12.4, 0, 14.8), (-14.4, 0, 12.75),
         (-17.4, 0, TAB_TOP), (-20.6, 0, TAB_TOP)]  # fmt: skip


def canopy(b):
    def out(p):
        level = V((0, 0, -1)) if p.z < 12.7 else V((p.x - HOOP.x, 0, p.z - HOOP.z))
        return level.normalized()

    per, across = b.pick(1, 2, 2), b.pick(1, 5, 5)
    arm = ARM if b.fine else ARM[1::2]
    wide = [2.6, 4.0, 3.9, 3.9, 4.0, 4.3, 4.6, 4.4, 3.8]
    wide = wide if b.fine else wide[1::2]
    shapes = []
    gaps = set()
    if b.fine:
        for first, last in ((5, 7), (8, 9), (10, 10)):  # the slots along each arm
            gaps |= {(i, j) for i in range(first, last + 1) for j in (2,)}
    for sign in (1, -1):
        rows = ribbon([(x, sign * y, z) for x, y, z in arm], wide, out, across, per)
        shapes.append(sheet(rows, 1.0, gaps))
    spine = SPINE if b.fine else [*SPINE[::3], SPINE[-1]]
    wide = [11.0, 11.0, 10.6, 9.6, 8.6, 7.6, 6.4, 5.2, 4.4, 4.2, 2.6]
    wide = wide if b.fine else [*wide[::3], wide[-1]]
    rows = ribbon(spine, wide, out, across, per)
    gaps = set()
    if b.fine:  # the hole over the camera's back, and the one that the antenna goes through
        gaps = {(i, j) for i in range(3, 7) for j in (1, 2, 3)}
        gaps |= {(i, j) for i in range(8, 11) for j in (2,)}
    shapes.append(sheet(rows, 1.0, gaps))
    if b.fine:
        # The front foot, and how it joins the arms
        foot = [(20.6, 0, TAB_TOP), (17.6, 0, TAB_TOP), (14.8, 0, 13.0), (12.6, 0, 15.0),
                (11.6, 0, 17.4)]  # fmt: skip
        shapes.append(sheet(ribbon(foot, [2.6, 4.2, 4.2, 4.4, 4.8], out, across, per), 1.0))
        for sign in (1, -1):
            link = [(11.7, sign * 0.6, 17.3), (11.8, sign * 4.5, 18.4), (11.7, sign * 10.2, 19.8)]
            shapes.append(sheet(ribbon(link, [2.2, 2.0, 2.4], lambda _: (1, 0, -0.5), 2, per), 1.0))
    b.add("Canopy", joined(*shapes), "canopy clear", rounder=1)

    # The collar round the lens, with a hood that reaches further at the top
    sides, r = b.pick(8, 32, 64), LENS / 2
    corners, faces, rings = [], [], 5
    for k in range(sides):
        a = 2 * math.pi * k / sides
        up = math.sin(a)
        ahead = 12.2 + 3.6 * max(0.0, up) ** 3 + 0.9 * abs(math.cos(a)) ** 4
        for s, radius in ((7.6, r + 0.15), (ahead, r + 0.3), (ahead, r + 1.0), (9.0, r + 1.15),
                          (7.6, r + 1.3)):  # fmt: skip
            corners.append(along(s, radius * math.cos(a), radius * up))
        for i in range(rings):
            m, q = (i + 1) % rings, (k + 1) % sides
            faces.append((k * rings + i, k * rings + m, q * rings + m, q * rings + i))
    b.add("Camera collar", (corners, faces), "canopy clear", sharp=50)
    if b.fine:
        lugs = [placed(box(3.4, 1.0, 3.0), along(9.8, s * 1.35, -7.0), LOOK) for s in (1, -1)]
        b.add("Collar lugs", joined(*lugs), "canopy clear", bevel=0.4)
        middle = along(9.8, 0, -7.3)
        screw = [
            cord([middle + V((0, 2.9, 0)), middle + V((0, 2.0, 0))], 1.15, 16),
            cord([middle + V((0, 2.1, 0)), middle - V((0, 2.4, 0))], 0.55, 10),
        ]
        b.add("Collar screw", joined(*screw), "steel")


def antenna(b):
    sides = b.pick(5, 14, 24)
    path = [(3.6, 0, 21.0), (-5.6, 0, 28.4), (-6.7, 0, 29.3), (-7.6, 0, 30.0), (-10.8, 0, 32.6)]
    b.add("Antenna sleeve", cord(path, [1.95, 1.95, 1.8, 1.3, 1.25], sides), "rubber")
    b.add("Antenna", cord([(-10.4, 0, 32.3), (-17.4, 0, 38.0)], b.pick(0.4, 0.35, 0.35),
          b.pick(3, 8, 12)), "white part")  # fmt: skip


def build(name, fine):
    b = Builder(name, fine)
    for part in (frame, motors, propellers, electronics, wiring, battery, camera, canopy, antenna):
        part(b)
    bpy.context.view_layer.update()
    return b


def triangles(collection):
    """Corner, normal and colour of every triangle, in the simulator's body axes: forward, right,
    down, in metres."""
    seen, out = bpy.context.evaluated_depsgraph_get(), []
    for thing in collection.objects:
        if thing.type != "MESH":
            continue
        shape = thing.evaluated_get(seen)
        mesh = shape.to_mesh()
        mesh.calc_loop_triangles()
        paint = PAINTS[thing.data.materials[0].name][0]
        colour = [int(paint[i : i + 2], 16) / 255 for i in (1, 3, 5)]
        turn = thing.matrix_world.to_3x3()
        for triangle in mesh.loop_triangles:
            n = (turn @ triangle.normal).normalized()
            for v in triangle.vertices:
                p = thing.matrix_world @ mesh.vertices[v].co
                out.append([p.x, -p.y, -p.z, n.x, -n.y, -n.z, *colour])
        shape.to_mesh_clear()
    return np.array(out, dtype=np.float32)


def export_browser(collection, path):
    """One mesh for each paint, but every propeller on its own so that it can turn."""
    seen = bpy.context.evaluated_depsgraph_get()
    groups, spare = {}, []
    for thing in list(collection.objects):
        if thing.type == "MESH":
            whose = (
                thing.name if thing.name.startswith("Propeller") else thing.data.materials[0].name
            )
            groups.setdefault(whose.split(".")[0], []).append(thing)
    for name, things in groups.items():
        spins = name.startswith("Propeller")
        middle = things[0].location.copy() if spins else V((0, 0, 0))
        copies = []
        for thing in things:
            mesh = bpy.data.meshes.new_from_object(thing.evaluated_get(seen))
            made = bpy.data.objects.new("part", mesh)
            made.matrix_world = thing.matrix_world.copy()
            bpy.context.scene.collection.objects.link(made)
            copies.append(made)
        bpy.ops.object.select_all(action="DESELECT")
        for made in copies:
            made.select_set(True)
        bpy.context.view_layer.objects.active = copies[0]
        if len(copies) > 1:
            bpy.ops.object.join()
        whole = bpy.context.view_layer.objects.active
        if not spins:
            bpy.ops.object.transform_apply(location=True, rotation=True, scale=True)
        whole.name = name.replace(" ", "_")
        if spins and (whole.location - middle).length >= 1e-6:
            raise RuntimeError(f"{whole.name} has moved from the point it turns about")
        spare.append(whole)
    # Letting light through is slow in a browser, so there clear plastic is see-through instead.
    kept = {}
    for name, (_, _, _, alpha, through) in PAINTS.items():
        if (paint := bpy.data.materials.get(name)) is None:
            continue
        node = paint.node_tree.nodes["Principled BSDF"]
        kept[name] = through
        node.inputs["Transmission Weight"].default_value = 0
        node.inputs["Alpha"].default_value = alpha
    bpy.ops.object.select_all(action="DESELECT")
    for whole in spare:
        whole.select_set(True)
    bpy.ops.export_scene.gltf(filepath=str(path), export_format="GLB", use_selection=True,
                              export_yup=True, export_texcoords=False,
                              export_animations=False)  # fmt: skip
    for name, through in kept.items():
        node = bpy.data.materials[name].node_tree.nodes["Principled BSDF"]
        node.inputs["Transmission Weight"].default_value = through
        node.inputs["Alpha"].default_value = 1
    count = sum(len(p.vertices) - 2 for w in spare for p in w.data.polygons)
    for whole in spare:
        bpy.data.objects.remove(whole)
    return count


def sizes(collection):
    """What the finished model measures, in mm, to hold against the published numbers."""
    seen = bpy.context.evaluated_depsgraph_get()

    def spread(*names):
        points = []
        for thing in collection.objects:
            if thing.type == "MESH" and (not names or thing.name in names):
                shape = thing.evaluated_get(seen)
                mesh = shape.to_mesh()
                points += [thing.matrix_world @ v.co for v in mesh.vertices]
                shape.to_mesh_clear()
        p = np.array(points) * 1000
        return (p.max(0) - p.min(0)).round(2).tolist()

    shafts = [np.array(o.location) for o in collection.objects if o.name.startswith("Propeller")]
    blades = collection.objects["Propeller front left"].data
    far = max(np.linalg.norm(a - c) for a in shafts for c in shafts) * 1000
    return {
        "wheelbase": round(float(far), 2),
        "frame": spread("Frame"),
        "motor bell": spread("Bell front left"),
        "propeller across": round(2000 * max(v.co.xy.length for v in blades.vertices), 2),
        "battery": spread("Battery"),
        "whole drone": spread(),
    }


def main():
    out = Path(sys.argv[sys.argv.index("--") + 1])
    bpy.ops.wm.read_factory_settings(use_empty=True)
    units = bpy.context.scene.unit_settings
    units.system, units.length_unit = "METRIC", "MILLIMETERS"

    far = build("Air65 for the swarm", 0)
    mesh = triangles(far.collection)
    np.save(REPO / "src/air65/assets/air65.npy", mesh)
    print("SWARM triangles", len(mesh) // 3)
    near = build("Air65 for the browser", 1)
    path = REPO / "src/air65/assets/air65.glb"
    print("BROWSER triangles", export_browser(near.collection, path), path.stat().st_size)
    for b in (far, near):
        for thing in list(b.collection.objects):
            bpy.data.objects.remove(thing)
        bpy.data.collections.remove(b.collection)
    bpy.ops.outliner.orphans_purge(do_recursive=True)

    full = build("Air65", 2)
    for name, value in sizes(full.collection).items():
        print("SIZE", name, value)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "air65.blend"), compress=True)


main()
