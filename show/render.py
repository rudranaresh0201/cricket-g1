"""Side by side: my clip | the robot in simulation, close up. usage: python render.py [stills]"""
import sys, json, pathlib, numpy as np, mujoco, imageio.v2 as iio
from PIL import Image, ImageDraw, ImageFont
H = pathlib.Path(__file__).resolve().parents[1]
m = mujoco.MjModel.from_binary_path(str(H / "show/run/model.mjb")); d = mujoco.MjData(m); z = np.load(H / "show/run/traj.npz")
score = json.load(open(H / "step8b/unzipped/result/scores_final.json"))
m.vis.global_.offwidth, m.vis.global_.offheight = 720, 720
m.vis.headlight.ambient[:] = 0.35; m.vis.headlight.diffuse[:] = 0.5
for g in range(m.ngeom):
    n = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, g) or ""
    if n.endswith("ball_vis"): m.geom_rgba[g, 3] = 0                      # show the ball at its real size
    if n.endswith("ball_geom"): m.geom_rgba[g] = [1.0, 0.18, 0.12, 1]; m.geom_group[g] = 0
free = [j for j in range(m.njnt) if m.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE]
root = next(m.jnt_qposadr[j] for j in free if "ball" not in (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j) or "") + (mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, m.jnt_bodyid[j]) or ""))
ren = mujoco.Renderer(m, 720, 720)


def shot_frame(q, start, azimuth, dist=3.0, elev=-9):
    d.qpos[:] = q; mujoco.mj_forward(m, d)
    cam = mujoco.MjvCamera(); cam.distance, cam.azimuth, cam.elevation = dist, azimuth, elev; cam.lookat[:] = [start[0], start[1], 0.95]
    ren.update_scene(d, cam); return ren.render().copy()


S = "/tmp/claude-1000/s/771157394566/scratchpad"
if len(sys.argv) > 2:                                              # same moments as my clip, at one angle
    az = float(sys.argv[2]); rows = []
    for s in ("pull", "straight", "cover"):
        q = z[s]; idx = [min(int((f / 30 + 0.5) * 50), len(q) - 1) for f in (0, 16, 32, 48, 64)]
        rows.append(np.concatenate([shot_frame(q[i], q[0, root:root + 2], az) for i in idx], 1))
    Image.fromarray(np.concatenate(rows, 0)).resize((1500, 900)).save(f"{S}/match.png"); sys.exit()
if len(sys.argv) > 1:
    rows = []
    for s in ("pull", "straight", "cover"):
        q = z[s]; k = int(z[s + "_hit"])
        rows.append(np.concatenate([shot_frame(q[k], q[0, root:root + 2], a) for a in (180, 210, 250, 295)], 1))
    Image.fromarray(np.concatenate(rows, 0)).resize((1440, 1080)).save(f"{S}/angles.png"); sys.exit()

# the video: my clip | robot, one shot after another, both on the same clock, shown at 0.6x
font = lambda s, b="": ImageFont.truetype(f"/usr/share/fonts/truetype/dejavu/DejaVuSans{b}.ttf", s)
W, HT, TOP, LW = 1134, 800, 80, 406
out = iio.get_writer(str(H / "show/cricket_three_shots.mp4"), fps=30, macro_block_size=2, quality=8)
picks = []
for s, folder, title in (("pull", "shot_a", "Pull"), ("straight", "straight", "Straight drive"), ("cover", "cover", "Cover drive")):
    clip = [Image.fromarray(f).resize((LW, 720)) for f in iio.get_reader(str(H / f"step1/{folder}/0_input_video.mp4"))]
    q = z[s][:-3]; start = q[0, root:root + 2].copy()
    for i, qi in enumerate(q):
        page = Image.new("RGB", (W, HT), (12, 12, 14))
        page.paste(clip[max(0, min(len(clip) - 1, round((i * 0.02 - 0.5) * 30)))], (0, TOP))
        page.paste(Image.fromarray(shot_frame(qi, start, 255, dist=3.1)), (LW + 8, TOP))
        dr = ImageDraw.Draw(page)
        dr.text((14, 10), title, font=font(30, "-Bold"), fill="white")
        dr.text((14, 50), "my video", font=font(18), fill=(170, 170, 176))
        dr.text((LW + 22, 12), "Unitree G1, in simulation", font=font(24), fill="white")
        dr.text((LW + 22, 48), f"hit {score[s]['hit']:.0f}%  ·  aim error {score[s]['aim']:.0f}°  ·  128 test balls", font=font(18), fill=(170, 170, 176))
        dr.text((W - 108, 48), "0.6× speed", font=font(16), fill=(120, 120, 126))
        out.append_data(np.asarray(page))
        if i == int(z[s + "_hit"]):
            picks.append(page.copy())
    for _ in range(18):
        out.append_data(np.asarray(page))
out.close()
Image.fromarray(np.concatenate([np.asarray(p) for p in picks], 1)).resize((W * 3 // 2, HT // 2)).save(f"{S}/hits.png")
