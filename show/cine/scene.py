"""Night-stadium render of the recorded motion. usage: blender -b -P scene.py -- stills|all"""
import bpy, json, math, pathlib, random, sys, time, numpy as np
from mathutils import Vector

HERE = pathlib.Path(__file__).resolve().parent
MODE = sys.argv[sys.argv.index("--") + 1]
Z = np.load(HERE / "scene.npz"); GEOMS = json.loads(str(Z["geoms"]))
SHOTS = ("pull", "straight", "cover")
CAM = {"pull": (285, 250, 3.5, 3.0, -8), "straight": (228, 262, 3.5, 3.0, -9), "cover": (274, 240, 3.5, 3.0, -9)}   # azimuth from/to, distance from/to, elevation
V = Vector((0.42, -0.90, 0)).normalized()                      # the way the thrown ball travels
SIDE = Vector((-V.y, V.x, 0))
random.seed(3)

bpy.ops.wm.read_factory_settings(use_empty=True)
sc = bpy.context.scene
col = sc.collection


def material(name, color, rough=0.5, metal=0.0, emit=None, strength=0.0, coat=0.0):
    m = bpy.data.materials.new(name); m.use_nodes = True
    b = m.node_tree.nodes["Principled BSDF"]
    b.inputs["Base Color"].default_value = (*color, 1); b.inputs["Roughness"].default_value = rough
    b.inputs["Metallic"].default_value = metal; b.inputs["Coat Weight"].default_value = coat
    if emit:
        b.inputs["Emission Color"].default_value = (*emit, 1); b.inputs["Emission Strength"].default_value = strength
    return m


def add(name, verts, faces, mat, smooth=True):
    me = bpy.data.meshes.new(name); me.from_pydata(verts, [], faces); me.update(); me.materials.append(mat)
    if smooth:
        for p in me.polygons:
            p.use_smooth = True
        me.set_sharp_from_angle(angle=math.radians(38))
    ob = bpy.data.objects.new(name, me); col.objects.link(ob); return ob


def box(name, sx, sy, sz, mat, loc=(0, 0, 0), rz=0.0, bevel=0.0):
    v = [(x * sx, y * sy, z * sz) for x in (-1, 1) for y in (-1, 1) for z in (-1, 1)]
    f = [(0, 1, 3, 2), (4, 6, 7, 5), (0, 4, 5, 1), (2, 3, 7, 6), (0, 2, 6, 4), (1, 5, 7, 3)]
    ob = add(name, v, f, mat, smooth=False); ob.location = loc; ob.rotation_euler.z = rz
    if bevel:
        mod = ob.modifiers.new("bevel", "BEVEL"); mod.width = bevel; mod.segments = 3
    return ob


def cylinder(name, r, h, mat, loc=(0, 0, 0), n=32):
    v = [(r * math.cos(2 * math.pi * i / n), r * math.sin(2 * math.pi * i / n), z) for z in (-h / 2, h / 2) for i in range(n)]
    f = [(i, (i + 1) % n, (i + 1) % n + n, i + n) for i in range(n)] + [tuple(range(n))[::-1], tuple(range(n, 2 * n))]
    ob = add(name, v, f, mat); ob.location = loc; return ob


def sphere(name, r, mat, n=24):
    v, f = [], []
    for j in range(n // 2 + 1):
        a = math.pi * j / (n // 2)
        v += [(r * math.sin(a) * math.cos(2 * math.pi * i / n), r * math.sin(a) * math.sin(2 * math.pi * i / n), r * math.cos(a)) for i in range(n)]
    for j in range(n // 2):
        f += [(j * n + i, (j + 1) * n + i, (j + 1) * n + (i + 1) % n, j * n + (i + 1) % n) for i in range(n)]
    return add(name, v, f, mat)


# ---------- the robot, bat and ball (shapes and sizes straight from the simulation) ----------
white = material("shell", (0.72, 0.74, 0.78), rough=0.28, metal=0.15, coat=0.4)
dark = material("joint", (0.018, 0.019, 0.022), rough=0.34, metal=0.75)
yellow = material("bat", (0.90, 0.42, 0.012), rough=0.36, coat=0.5)
grip = material("grip", (0.012, 0.012, 0.014), rough=0.7)
red = material("ball", (0.55, 0.008, 0.006), rough=0.3, emit=(1.0, 0.05, 0.02), strength=1.6, coat=0.6)
parts = []
for k, g in enumerate(GEOMS):
    n = g["name"]
    if n.endswith("bat_blade"):
        ob = box("blade", *g["size"], yellow, bevel=0.012)
    elif n.endswith("bat_handle"):
        ob = cylinder("handle", g["size"][0], 2 * g["size"][1], grip)
    elif n.endswith("ball_geom"):
        ob = sphere("ball", g["size"][0], red); BALL = k
    else:
        i = g["g"]
        ob = add(f"g{i}", Z[f"v{i}"].tolist(), Z[f"f{i}"].tolist(), white if g["rgba"][0] > 0.4 else dark)
    ob.rotation_mode = "QUATERNION"; parts.append(ob)

# ---------- ground, pitch, stumps ----------
grass = material("grass", (0.02, 0.09, 0.025), rough=0.85)
nt = grass.node_tree; bsdf = nt.nodes["Principled BSDF"]
tc = nt.nodes.new("ShaderNodeNewGeometry")
dot = nt.nodes.new("ShaderNodeVectorMath"); dot.operation = "DOT_PRODUCT"; dot.inputs[1].default_value = SIDE
nt.links.new(tc.outputs["Position"], dot.inputs[0])
wave = nt.nodes.new("ShaderNodeMath"); wave.operation = "SINE"
mul = nt.nodes.new("ShaderNodeMath"); mul.operation = "MULTIPLY"; mul.inputs[1].default_value = 1.9
nt.links.new(dot.outputs["Value"], mul.inputs[0]); nt.links.new(mul.outputs[0], wave.inputs[0])
step = nt.nodes.new("ShaderNodeMath"); step.operation = "GREATER_THAN"; step.inputs[1].default_value = 0.0
nt.links.new(wave.outputs[0], step.inputs[0])
noise = nt.nodes.new("ShaderNodeTexNoise"); noise.inputs["Scale"].default_value = 38; noise.inputs["Detail"].default_value = 6
nt.links.new(tc.outputs["Position"], noise.inputs["Vector"])
mixf = nt.nodes.new("ShaderNodeMath"); mixf.operation = "MULTIPLY_ADD"; mixf.inputs[1].default_value = 0.35
nt.links.new(step.outputs[0], mixf.inputs[0]); nt.links.new(noise.outputs["Fac"], mixf.inputs[2])
ramp = nt.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = 0.35; ramp.color_ramp.elements[0].color = (0.006, 0.035, 0.008, 1)
ramp.color_ramp.elements[1].position = 1.0; ramp.color_ramp.elements[1].color = (0.030, 0.140, 0.028, 1)
nt.links.new(mixf.outputs[0], ramp.inputs[0]); nt.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
add("ground", [(-90, -90, 0), (90, -90, 0), (90, 90, 0), (-90, 90, 0)], [(0, 1, 2, 3)], grass, smooth=False)

clay = material("pitch", (0.30, 0.19, 0.085), rough=0.9)
nt = clay.node_tree; bsdf = nt.nodes["Principled BSDF"]
pos = nt.nodes.new("ShaderNodeNewGeometry"); noise = nt.nodes.new("ShaderNodeTexNoise")
noise.inputs["Scale"].default_value = 9; noise.inputs["Detail"].default_value = 8
ramp = nt.nodes.new("ShaderNodeValToRGB")
ramp.color_ramp.elements[0].position = 0.3; ramp.color_ramp.elements[0].color = (0.19, 0.115, 0.05, 1)
ramp.color_ramp.elements[1].position = 0.75; ramp.color_ramp.elements[1].color = (0.36, 0.24, 0.11, 1)
nt.links.new(pos.outputs["Position"], noise.inputs["Vector"]); nt.links.new(noise.outputs["Fac"], ramp.inputs[0])
nt.links.new(ramp.outputs[0], bsdf.inputs["Base Color"])
ANG = math.atan2(V.y, V.x)
box("strip", 6.0, 1.35, 0.002, clay, loc=-V * 4.2, rz=ANG)
chalk = material("chalk", (0.8, 0.8, 0.76), rough=0.8, emit=(0.8, 0.8, 0.76), strength=0.12)
for along in (0.85, -0.45):
    box("crease", 0.02, 1.5 if along > 0 else 1.83, 0.004, chalk, loc=V * along, rz=ANG)
for s in (-1, 1):
    box("return", 1.1, 0.02, 0.004, chalk, loc=V * 0.55 + SIDE * s * 0.95, rz=ANG)
wood = material("stump", (0.55, 0.33, 0.12), rough=0.35, coat=0.6)
led = material("led", (0.9, 0.3, 0.05), emit=(1.0, 0.33, 0.04), strength=5.0)
for s in (-1, 0, 1):
    p = V * 0.92 + SIDE * s * 0.095
    cylinder("stump", 0.019, 0.71, wood, loc=p + Vector((0, 0, 0.355)))
    cylinder("cap", 0.021, 0.022, led, loc=p + Vector((0, 0, 0.705)))
for s in (-0.5, 0.5):
    box("bail", 0.012, 0.052, 0.008, led, loc=V * 0.92 + SIDE * s * 0.095 + Vector((0, 0, 0.728)), rz=ANG, bevel=0.006)

# ---------- stadium: boundary boards, crowd lights, floodlights ----------
boards = material("boards", (0.01, 0.02, 0.05), emit=(0.03, 0.16, 0.55), strength=1.4)
N = 160
v = [(30 * math.cos(2 * math.pi * i / N), 30 * math.sin(2 * math.pi * i / N), z) for z in (0.05, 0.75) for i in range(N)]
add("boards", v, [(i, (i + 1) % N, (i + 1) % N + N, i + N) for i in range(N) if i % 8], boards, smooth=False)
stand = material("stand", (0.006, 0.008, 0.016), rough=1.0)
v = [(r * math.cos(2 * math.pi * i / N), r * math.sin(2 * math.pi * i / N), z) for r, z in ((31, 0.0), (48, 10.0)) for i in range(N)]
add("stand", v, [(i, (i + 1) % N, (i + 1) % N + N, i + N) for i in range(N)], stand, smooth=False)
tints = [material(f"fan{i}", (0, 0, 0), emit=c, strength=s) for i, (c, s) in enumerate((((1.0, 0.6, 0.25), 9), ((0.45, 0.65, 1.0), 8), ((1.0, 0.95, 0.85), 11)))]
octa = [(1, 0, 0), (-1, 0, 0), (0, 1, 0), (0, -1, 0), (0, 0, 1), (0, 0, -1)]
tri = [(0, 2, 4), (2, 1, 4), (1, 3, 4), (3, 0, 4), (2, 0, 5), (1, 2, 5), (3, 1, 5), (0, 3, 5)]
for j, t in enumerate(tints):
    v, f = [], []
    for _ in range(260):
        a, u = random.uniform(0, 2 * math.pi), random.random()
        r, z, s = 31.3 + 15 * u, 0.9 + 8.8 * u + random.uniform(-.1, .1), random.uniform(0.035, 0.07)
        base = len(v)
        v += [(r * math.cos(a) + x * s, r * math.sin(a) + y * s, z + w * s) for x, y, w in octa]
        f += [tuple(base + i for i in q) for q in tri]
    add(f"crowd{j}", v, f, t, smooth=False)
lamp = material("lamp", (0, 0, 0), emit=(0.85, 0.92, 1.0), strength=38)
steel = material("steel", (0.03, 0.035, 0.045), rough=0.5, metal=0.8)
for deg in (205, 252, 300, 20, 118):
    a = math.radians(deg); p = Vector((34 * math.cos(a), 34 * math.sin(a), 0)); across = Vector((-math.sin(a), math.cos(a), 0))
    cylinder("pole", 0.16, 6.0, steel, loc=p + Vector((0, 0, 3.0)), n=12)
    for i in range(-3, 4):
        for h in range(3):
            o = sphere("bulb", 0.12, lamp, n=10); o.location = p + across * i * 0.36 + Vector((0, 0, 5.8 + h * 0.36))

# ---------- light ----------
world = bpy.data.worlds.new("night"); sc.world = world; world.use_nodes = True
bg = world.node_tree.nodes["Background"]; bg.inputs[0].default_value = (0.004, 0.007, 0.018, 1); bg.inputs[1].default_value = 1.0


def aim(ob, target):
    ob.rotation_euler = (Vector(target) - ob.location).to_track_quat("-Z", "Y").to_euler()


def light(kind, energy, color, loc, size=1.0, target=(0, 0, 0.8)):
    l = bpy.data.lights.new(kind, kind); l.energy = energy; l.color = color
    if kind == "AREA":
        l.size = size
    if kind == "SUN":
        l.angle = math.radians(8)
    o = bpy.data.objects.new(kind, l); col.objects.link(o); o.location = loc; aim(o, target); return o


light("SUN", 2.6, (1.0, 0.92, 0.82), (3.5, 2.5, 6.0))
light("AREA", 170, (0.25, 0.50, 1.0), (-2.6, -1.8, 2.3), size=0.8)
light("AREA", 110, (1.0, 0.48, 0.18), (2.8, -1.6, 1.7), size=0.6)
light("AREA", 55, (0.8, 0.88, 1.0), (-1.2, 2.8, 2.6), size=2.5)

# ---------- ball trails ----------
hot = material("trail", (0, 0, 0), emit=(1.0, 0.36, 0.04), strength=5)
cool = material("trail_in", (0, 0, 0), emit=(0.75, 0.82, 1.0), strength=1.6)


def trail(name, mat):
    cu = bpy.data.curves.new(name, "CURVE"); cu.dimensions = "3D"; cu.bevel_depth = 0.014; cu.bevel_resolution = 3; cu.use_fill_caps = True
    cu.materials.append(mat); o = bpy.data.objects.new(name, cu); col.objects.link(o); return o


T_IN, T_OUT = trail("in", cool), trail("out", hot)


def draw(ob, pts, thin):
    cu = ob.data; cu.splines.clear()
    if len(pts) < 2:
        return
    sp = cu.splines.new("POLY"); sp.points.add(len(pts) - 1)
    for i, p in enumerate(pts):
        sp.points[i].co = (*p, 1); sp.points[i].radius = thin + (1 - thin) * i / (len(pts) - 1)


# ---------- time: normal is 0.6x (one 20 ms step per 30 fps frame), slow around the hit ----------
data, timeline = {}, []
for s in SHOTS:
    p, q, hit = Z[f"{s}_pos"].copy(), Z[f"{s}_quat"].copy(), int(Z[f"{s}_hit"])
    p[:, :, :2] -= np.median(p[:, :, :2], axis=(0, 1))                    # robot to the middle of the pitch
    for t in range(1, len(q)):
        flip = (q[t] * q[t - 1]).sum(-1) < 0; q[t][flip] *= -1
    b = p[:, BALL]; launch = int(np.nonzero(np.linalg.norm(b - b[0], axis=1) > 0.05)[0][0])
    data[s] = (p, q, hit, launch)
    t, end = 0.0, len(p) - 1
    while t <= end:
        timeline.append((s, t))
        t += 50 / 30                                                     # normal speed: 50 sim steps a second, 30 frames
    timeline += [(s, float(end))] * 6                                    # short hold
json.dump(timeline, open(HERE / "timeline.json", "w"))


def pose(s, t):
    p, q, _, _ = data[s]; i = min(int(t), len(p) - 1); j = min(i + 1, len(p) - 1); u = t - i
    pp = (1 - u) * p[i] + u * p[j]; qq = (1 - u) * q[i] + u * q[j]
    return pp, qq / np.linalg.norm(qq, axis=1, keepdims=True)


cam_d = bpy.data.cameras.new("cam"); cam = bpy.data.objects.new("cam", cam_d); col.objects.link(cam); sc.camera = cam
cam_d.sensor_fit = "VERTICAL"; cam_d.sensor_height = 36; cam_d.lens = 54
focus = bpy.data.objects.new("focus", None); col.objects.link(focus)
cam_d.dof.use_dof = True; cam_d.dof.focus_object = focus; cam_d.dof.aperture_fstop = 1.1
cam.rotation_mode = "QUATERNION"
span = {s: [i for i, (n, _) in enumerate(timeline) if n == s] for s in SHOTS}
ease = lambda u: u * u * (3 - 2 * u)
for f, (s, t) in enumerate(timeline):
    pp, qq = pose(s, t); hit, launch = data[s][2], data[s][3]
    for k, ob in enumerate(parts):
        ob.location = pp[k]; ob.rotation_quaternion = qq[k]
        ob.keyframe_insert("location", frame=f); ob.keyframe_insert("rotation_quaternion", frame=f)
    parts[BALL].hide_render = t < launch; parts[BALL].keyframe_insert("hide_render", frame=f)
    az0, az1, d0, d1, el = CAM[s]; u = ease((f - span[s][0]) / max(len(span[s]) - 1, 1))
    az, dist, el = math.radians(az0 + (az1 - az0) * u), d0 + (d1 - d0) * u, math.radians(el)
    look = Vector((0, 0, 0.80))
    cam.location = look - dist * Vector((math.cos(el) * math.cos(az), math.cos(el) * math.sin(az), math.sin(el)))
    rot = (look - cam.location).to_track_quat("-Z", "Y")
    cam.rotation_quaternion = rot; focus.location = look
    cam.keyframe_insert("location", frame=f); cam.keyframe_insert("rotation_quaternion", frame=f)
    focus.keyframe_insert("location", frame=f)

# ---------- render settings ----------
sc.render.engine = "BLENDER_EEVEE_NEXT"
sc.eevee.taa_render_samples = 24
sc.render.resolution_x, sc.render.resolution_y = 1314, 1080           # the right-hand panel of a 1920x1080 split
sc.render.image_settings.file_format = "JPEG"; sc.render.image_settings.quality = 95
sc.view_settings.view_transform = "AgX"; sc.view_settings.look = "AgX - Medium High Contrast"
sc.render.motion_blur_shutter = 0.5
sc.use_nodes = True
tree = sc.node_tree; tree.nodes.clear()
rl = tree.nodes.new("CompositorNodeRLayers"); glare = tree.nodes.new("CompositorNodeGlare"); comp = tree.nodes.new("CompositorNodeComposite")
glare.glare_type = "BLOOM"; glare.quality = "HIGH"
for key, val in (("Threshold", 1.1), ("Strength", 0.55), ("Size", 0.55)):
    glare.inputs[key].default_value = val
tree.links.new(rl.outputs["Image"], glare.inputs["Image"]); tree.links.new(glare.outputs["Image"], comp.inputs["Image"])

OUT = HERE / ("stills_1x" if MODE == "stills" else "frames_1x"); OUT.mkdir(exist_ok=True)
frames = range(len(timeline))
if MODE == "stills":
    frames = [min(span[s], key=lambda f: abs(timeline[f][1] - data[s][2] - d)) for s in SHOTS for d in (-30, 0, 16)]
t0 = time.time()
for c, f in enumerate(frames):
    s, t = timeline[f]; p, _, hit, launch = data[s]
    sc.frame_set(f)
    now = pose(s, t)[0][BALL]
    path = lambda a, b: [p[i, BALL] for i in range(a, b)]
    draw(T_IN, path(max(launch, int(t) - 12), min(int(t), hit) + 1) + ([now] if t < hit else []) if launch <= t < hit + 8 else [], 0.05)
    draw(T_OUT, path(hit, int(t) + 1) + [now] if t > hit else [], 0.30)
    sc.render.use_motion_blur = 0 < f < len(timeline) - 1 and timeline[f - 1][0] == timeline[f + 1][0]
    sc.render.filepath = str(OUT / f"{f:04d}.jpg")
    bpy.ops.render.render(write_still=True)
    if c % 25 == 0:
        print(f"RENDERED {c + 1}/{len(frames)} {time.time() - t0:.0f}s", flush=True)
print(f"DONE {len(frames)} frames {time.time() - t0:.0f}s", flush=True)
