"""Score one policy on all three shots, each on the first attempt of each robot.
usage: python cricket_run8b.py eval8b <ckpt> [robots per shot=64] [video dir]     env: CRICKET_SHOTS, CRICKET_MOTION
Pass marks (fixed before training, see PASS below)."""
import os, sys, json, math
import numpy as np, torch
from dataclasses import asdict
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
import cricket_task8b as ct

PASS = dict(hit=90, aim=25, body=6.0, bat=2.5, hands=2.0, fell=5)   # %, deg, cm, m/s, cm, %
ck = sys.argv[1]; per = int(sys.argv[2]) if len(sys.argv) > 2 else 64
vdir = sys.argv[3] if len(sys.argv) > 3 else None
dev = "cuda:0" if torch.cuda.is_available() else "cpu"
S = ct.shots()["shots"]; ns = len(S); N = per * ns
cfg = load_env_cfg("Cricket-Tracking-G1", play=True)
cfg.commands["motion"].motion_file = os.environ["CRICKET_MOTION"]
cfg.commands["motion"].debug_vis = False
cfg.scene.num_envs = N
cfg.seed = int(os.environ.get("EVAL_SEED", "1234"))           # balls the policy never trained on
if vdir:
    cfg.viewer.width, cfg.viewer.height, cfg.viewer.max_extra_envs = 960, 720, 0
    cfg.viewer.distance, cfg.viewer.elevation = 2.6, -6.0
agent = load_rl_cfg("Cricket-Tracking-G1")
base = ManagerBasedRlEnv(cfg=cfg, device=dev, render_mode="rgb_array" if vdir else None)
env = RslRlVecEnvWrapper(base, clip_actions=agent.clip_actions)
runner = load_runner_cls("Cricket-Tracking-G1")(env, asdict(agent), device=dev)
runner.load(ck, load_cfg={"actor": True}, strict=True, map_location=dev)
pol = runner.get_inference_policy(device=dev)
u = env.unwrapped
cmd = u.command_manager.get_term("motion"); rb = u.scene["robot"]; ball = u.scene["ball"]; sens = u.scene["bat_ball"]
grip = rb.site_names.index("bat_grip") if ct.HANDS else None
palm = rb.site_names.index("bat_palm") if ct.HANDS else None
obs = env.get_observations()
shot = cmd.clip().clone()
assert bool((shot == torch.arange(N, device=dev) % ns).all()), "robots are not on their own shot"
k = cmd.c_k[shot]; tgt = cmd.c_tgt[shot]
z = lambda fill=0.0: torch.full((N,), fill, device=dev)
alive = torch.ones(N, dtype=torch.bool, device=dev); hit = ~alive; fell = ~alive
since = z(-1.0); bat = z(); err = z(180.0); elev = z(); ex = z(); body = z(); gap = z(); steps = z()
frames = [[] for _ in range(ns)]
last = int(cmd.c_k.max()) + 14
with torch.no_grad():
    for t in range(last):
        obs, _, dones, _ = env.step(pol(obs))
        done = dones.bool()
        fell |= done & alive & (t < k + 10)
        alive &= ~done
        local = cmd.local_step()
        counting = alive & (local <= k + 12)
        h = (torch.norm(sens.data.force_history, dim=-1) > 0.5).any(-1).any(-1)
        new = h & ~hit & counting
        hit |= new
        bat = torch.where(new, ct.blade_speed(u), bat)
        since = torch.where(new, z(), torch.where(since >= 0, since + 1, since))
        now = (since == 4) & alive
        v = ball.data.root_link_lin_vel_w
        cos = (v[:, :2] * tgt).sum(-1) / v[:, :2].norm(dim=-1).clamp(min=1e-6)
        err = torch.where(now, torch.rad2deg(torch.arccos(cos.clamp(-1, 1))), err)
        elev = torch.where(now, torch.rad2deg(torch.atan2(v[:, 2], v[:, :2].norm(dim=-1))), elev)
        ex = torch.where(now, v.norm(dim=-1), ex)
        body += torch.where(counting, cmd.metrics["error_body_pos"], z()); steps += counting.float()
        if grip is not None:
            g = (rb.data.site_pos_w[:, grip] - rb.data.site_pos_w[:, palm]).norm(dim=-1)
            gap = torch.where(counting, torch.maximum(gap, g), gap)
        if vdir:
            for i in range(ns):
                if t <= int(cmd.c_end[i] - cmd.c_start[i]) - 2 and t < last:
                    base._offline_renderer._env_ids = (i,)
                    frames[i].append(base.render())
body = 100 * body / steps.clamp(min=1); gap = 100 * gap
out = {}
for i, s in enumerate(S):
    m = shot == i; hm = m & hit
    avg = lambda x, mask: float(x[mask].mean()) if bool(mask.any()) else float("nan")
    r = dict(hit=100 * float(hit[m].float().mean()), aim=avg(err, hm), within30=100 * float((hm & (err < 30)).sum()) / int(m.sum()),
             elev=avg(elev, hm), exit=avg(ex, hm), bat=avg(bat, hm), body=avg(body, m), hands=avg(gap, m), fell=100 * float(fell[m].float().mean()))
    ok = (r["hit"] >= PASS["hit"] and r["aim"] <= PASS["aim"] and r["body"] <= PASS["body"] and r["bat"] >= PASS["bat"]
          and r["hands"] <= PASS["hands"] and r["fell"] <= PASS["fell"])
    out[s["name"]] = dict(r, passed=bool(ok))
    print(f"SCORE {s['name']:9s} hit {r['hit']:3.0f}%  aim_err {r['aim']:3.0f}deg  within30 {r['within30']:3.0f}%  elev {r['elev']:3.0f}  ball {r['exit']:4.1f}m/s  "
          f"bat {r['bat']:.1f}m/s  body_err {r['body']:.1f}cm  hand_gap {r['hands']:.1f}cm  fell {r['fell']:.0f}%  {'PASS' if ok else 'not yet'}", flush=True)
if os.environ.get("EVAL_JSON"):
    json.dump(out, open(os.environ["EVAL_JSON"], "w"), indent=1)
if vdir:
    import imageio.v2 as imageio
    os.makedirs(vdir, exist_ok=True)
    for i, s in enumerate(S):
        imageio.mimsave(f"{vdir}/{s['name']}.mp4", frames[i], fps=50, macro_block_size=2)
        imageio.mimsave(f"{vdir}/{s['name']}_slow.mp4", frames[i], fps=20, macro_block_size=2)
    print("videos in", vdir)
env.close()
