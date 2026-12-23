"""Pictures of the model from the same places as BETAFPV's, to hold against the real drone.

blender --background air65.blend --python model/render.py -- OUT_DIR [small] [view ...]

It draws on the processor, so it leaves the graphics card alone.
"""

import sys
from pathlib import Path

import bpy
from mathutils import Matrix, Vector

# Where the camera is (metres: forward, left, up), what it looks at, its lens in mm, and which way
# is up in the picture
VIEWS = {
    "front": ((0.235, 0.125, 0.215), (0.0, 0.0, 0.004), 80, (0, 0, 1)),
    "top": ((0.0, 0.0, 0.36), (0.0, 0.0, 0.0), 130, (1, 0, 0)),
    "side": ((0.0, 0.33, 0.035), (0.0, 0.0, 0.011), 105, (0, 0, 1)),
    "rear": ((-0.24, -0.09, 0.13), (0.0, 0.0, 0.006), 85, (0, 0, 1)),
    "bottom": ((0.02, 0.03, -0.36), (-0.004, 0.0, 0.0), 125, (1, 0, 0)),
    "close": ((0.075, 0.105, 0.075), (0.004, 0.006, 0.008), 70, (0, 0, 1)),
}


def main():
    words = sys.argv[sys.argv.index("--") + 1 :]
    small = "small" in words
    out, names = Path(words[0]), [w for w in words[1:] if w != "small"] or list(VIEWS)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.device = "CPU"
    scene.cycles.samples = 24 if small else 128
    scene.cycles.use_denoising = True
    scene.render.threads_mode, scene.render.threads = "FIXED", 8
    scene.render.resolution_x = scene.render.resolution_y = 800 if small else 1600
    scene.view_settings.view_transform = "Standard"

    world = bpy.data.worlds.new("Studio")
    scene.world = world
    world.use_nodes = True
    world.node_tree.nodes["Background"].inputs[0].default_value = (0.9, 0.93, 0.96, 1)
    world.node_tree.nodes["Background"].inputs[1].default_value = 0.75
    for place, power, size in (((0.3, 0.4, 0.6), 5, 0.4), ((-0.4, -0.3, 0.5), 2.5, 0.5),
                               ((0.1, -0.2, -0.5), 1.5, 0.5)):  # fmt: skip
        light = bpy.data.lights.new("Lamp", "AREA")
        light.energy, light.size = power, size
        lamp = bpy.data.objects.new("Lamp", light)
        lamp.location = place
        lamp.rotation_euler = (-Vector(place)).to_track_quat("-Z", "Y").to_euler()
        scene.collection.objects.link(lamp)
    white = bpy.data.materials.new("Paper")
    white.use_nodes = True
    white.node_tree.nodes["Principled BSDF"].inputs["Base Color"].default_value = (0.8, 0.8, 0.8, 1)
    bpy.ops.mesh.primitive_plane_add(size=6, location=(0, 0, -0.0092))
    paper = bpy.context.object
    paper.data.materials.append(white)

    lens = bpy.data.cameras.new("Eye")
    lens.clip_start = 0.005
    eye = bpy.data.objects.new("Eye", lens)
    scene.collection.objects.link(eye)
    scene.camera = eye
    for name in names:
        place, target, focal, up = VIEWS[name]
        paper.hide_render = name == "bottom"
        ahead = (Vector(target) - Vector(place)).normalized()
        right = ahead.cross(Vector(up)).normalized()
        above = right.cross(ahead)
        turn = [[right[i], above[i], -ahead[i]] for i in range(3)]
        eye.matrix_world = Matrix([[*turn[i], place[i]] for i in range(3)] + [[0, 0, 0, 1]])
        lens.lens = focal
        scene.render.filepath = str(out / f"air65-{name}.png")
        bpy.ops.render.render(write_still=True)


main()
