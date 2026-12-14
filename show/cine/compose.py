"""Split screen at normal speed: my clip | the Blender render. Two versions: plain, and with a small raw-simulation
window seen from the same angle. usage: python compose.py [stills]"""
import json, pathlib, sys, numpy as np, imageio.v2 as iio, mujoco
from PIL import Image, ImageDraw, ImageFont
HERE = pathlib.Path(__file__).resolve().parent; H = HERE.parents[1]
score = json.load(open(H / "step8b/unzipped/result/scores_final.json"))
timeline = json.load(open(HERE / "timeline.json"))
META = {"pull": ("shot_a", "PULL"), "straight": ("straight", "STRAIGHT DRIVE"), "cover": ("cover", "COVER DRIVE")}
CAM = {"pull": (285, 250, 3.5, 3.0, -8), "straight": (228, 262, 3.5, 3.0, -9), "cover": (274, 240, 3.5, 3.0, -9)}   # as in scene.py
font = lambda s, b="": ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{b}.ttf", s)
W, HT, LW, IW, IH = 1920, 1080, 606, 394, 324
clips = {s: [Image.fromarray(f).resize((LW, HT)) for f in iio.get_reader(str(H / f"step1/{META[s][0]}/0_input_video.mp4"))] for s in META}
shade = np.zeros((HT, W, 4), np.uint8)
shade[:210, :, 3] = np.linspace(170, 0, 210).astype(np.uint8)[:, None]
shade[-170:, :, 3] = np.linspace(0, 190, 170).astype(np.uint8)[:, None]
shade = Image.fromarray(shade)
STILLS = len(sys.argv) > 1

# the raw simulation, as MuJoCo itself draws it
m = mujoco.MjModel.from_binary_path(str(H / "show/run/model.mjb")); d = mujoco.MjData(m)
traj, scene = np.load(H / "show/run/traj.npz"), np.load(HERE / "scene.npz")
m.vis.global_.offwidth, m.vis.global_.offheight = IW, IH
m.vis.global_.fovy = 36.9                                              # same lens as the Blender camera
m.vis.headlight.ambient[:] = 0.35; m.vis.headlight.diffuse[:] = 0.5
for g in range(m.ngeom):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    if n.endswith("ball_vis"):
        m.geom_rgba[g, 3] = 0
    if n.endswith("ball_geom"):
        m.geom_rgba[g] = [1.0, 0.18, 0.12, 1]; m.geom_group[g] = 0
ren = mujoco.Renderer(m, IH, IW)
span = {s: [i for i, (n, _) in enumerate(timeline) if n == s] for s in META}
centre = {s: np.median(scene[f"{s}_pos"][:, :, :2], axis=(0, 1)) for s in META}
ease = lambda u: u * u * (3 - 2 * u)


def raw(f):
    s, t = timeline[f]
    d.qpos[:] = traj[s][min(int(round(t)), len(traj[s]) - 4)]; mujoco.mj_forward(m, d)
    az0, az1, d0, d1, el = CAM[s]; u = ease((f - span[s][0]) / max(len(span[s]) - 1, 1))
    cam = mujoco.MjvCamera(); cam.azimuth, cam.distance, cam.elevation = az0 + (az1 - az0) * u, 0.8 * (d0 + (d1 - d0) * u), el
    cam.lookat[:] = [*centre[s], 0.80]
    ren.update_scene(d, cam); return Image.fromarray(ren.render())


def compose(f, with_raw):
    s, t = timeline[f]
    page = Image.new("RGBA", (W, HT))
    page.paste(clips[s][max(0, min(len(clips[s]) - 1, round((t * 0.02 - 0.5) * 30)))], (0, 0))
    page.paste(Image.open(HERE / ("stills_1x" if STILLS else "frames_1x") / f"{f:04d}.jpg"), (LW, 0))
    page.alpha_composite(shade); page = page.convert("RGB"); dr = ImageDraw.Draw(page)
    dr.rectangle([LW - 3, 0, LW + 2, HT], fill=(240, 240, 242))
    dr.text((34, 30), "my video", font=font(44, "-Bold"), fill="white", stroke_width=2, stroke_fill=(0, 0, 0))
    dr.text((LW + 36, 26), META[s][1], font=font(62, "-Bold"), fill="white")
    dr.text((LW + 38, 104), "Unitree G1 · simulation", font=font(32), fill=(200, 206, 218))
    if with_raw:
        x, y = LW + 24, HT - IH - 24
        dr.rectangle([x - 3, y - 3, x + IW + 2, y + IH + 2], fill=(240, 240, 242))
        page.paste(raw(f), (x, y))
        dr.text((x + 12, y + 8), "raw simulation (MuJoCo)", font=font(22, "-Bold"), fill="white", stroke_width=2, stroke_fill=(0, 0, 0))
    dr.text((W - 36, HT - 100), f"hit {score[s]['hit']:.0f}%", font=font(50, "-Bold"), fill="white", anchor="ra")
    dr.text((W - 36, HT - 44), f"aim error {score[s]['aim']:.0f}° · 128 balls", font=font(28), fill=(200, 206, 218), anchor="ra")
    return page


if STILLS:
    ids = [int(p.stem) for p in sorted((HERE / "stills_1x").glob("*.jpg"))]
    sheet = Image.new("RGB", (W, HT))
    for i, f in enumerate(ids):
        sheet.paste(compose(f, True).resize((W // 3, HT // 3)), ((i % 3) * W // 3, (i // 3) * HT // 3))
    sheet.save(HERE / "sheet_split.jpg", quality=92)
else:
    for name, with_raw in (("cricket_split", False), ("cricket_split_raw", True)):
        out = iio.get_writer(str(H / f"show/{name}.mp4"), fps=30, macro_block_size=2, codec="libx264",
                             ffmpeg_params=["-crf", "19", "-preset", "slow"], quality=None)
        for f in range(len(timeline)):
            out.append_data(np.asarray(compose(f, with_raw)))
        out.close(); print(name, len(timeline), "frames", len(timeline) / 30, "s")
