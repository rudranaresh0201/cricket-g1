"""Cricket task for mjlab: G1 + bat (with collisions) + ball that flies in on the reference motion's clock.

Import this module BEFORE mjlab's train/play scripts (see cricket_run.py). It
  1. patches g1_constants.get_spec so the G1 holds a bat (blade collides only with the ball),
  2. registers the task "Cricket-Tracking-G1" = the normal tracking task + a ball entity,
     ball observations (actor + critic, appended at the END so old weights can be widened),
     a bat-ball contact sensor and two extra rewards (contact bonus, exit speed).
All numbers can be changed with environment variables (see the top constants).
"""
import dataclasses
import math
import os

import mujoco
import numpy as np
import torch

import mjlab.asset_zoo.robots.unitree_g1.g1_constants as g1c

BAT_KG = float(os.environ.get("BAT_KG", "0.5"))
BALL_R = float(os.environ.get("BALL_R", "0.040"))      # m (a real cricket ball is 0.036)
BALL_KG = float(os.environ.get("BALL_KG", "0.16"))
BALL_SPEED = float(os.environ.get("BALL_SPEED", "5.0"))  # m/s, horizontal flight speed
BALL_T = float(os.environ.get("BALL_T", "0.46"))        # s of flight (multiple of 0.02)
JIT = float(os.environ.get("BALL_JITTER", "1.0"))       # 0 = identical ball every time
W_HIT = float(os.environ.get("W_HIT", "100"))
W_EXIT = float(os.environ.get("W_EXIT", "10"))
EXIT_CAP = float(os.environ.get("EXIT_CAP", "6"))     # m/s: no extra reward for hitting faster than this
W_FLICK = float(os.environ.get("W_FLICK", "10"))     # penalty weight for a blade faster than the video
FLICK_CAP = float(os.environ.get("FLICK_CAP", "5"))   # m/s: blade (sweet spot) speed above this is penalised
EXIT_WIN = int(os.environ.get("EXIT_WIN", "10"))      # steps after the hit that the exit-speed reward is paid
VJIT = float(os.environ.get("BALL_VJIT", "0.10"))     # m, height jitter (+-)
LJIT = float(os.environ.get("BALL_LJIT", "0.06"))     # m, sideways jitter (+-)
TJIT = float(os.environ.get("BALL_TJIT", "0.04"))     # s of arrival-time jitter
W_DIR = float(os.environ.get("W_DIR", "15"))        # reward for sending the ball towards the plan's target direction
SWING_MIN = float(os.environ.get("SWING_MIN", "2.5"))   # m/s: ball rewards shrink if the blade was slower than this at contact
W_HANDS = float(os.environ.get("W_HANDS", "3"))       # keep both hands where the video has them
W_TRACK = float(os.environ.get("W_TRACK", "1.5"))     # multiplier on the imitation rewards
SOLREF_ZETA = float(os.environ.get("BALL_ZETA", "0.25"))  # lower = bouncier
FPS = 50
SWEET = 0.35          # m along the bat from the bat origin: where we aim the ball
BAT_POS = (0.10, 0.0, 0.0)
G = np.array([0.0, 0.0, -9.81])

_orig_get_spec = g1c.get_spec


def _quat_to_mat(q):
    q = np.asarray(q, dtype=np.float64)
    w, x, y, z = q[..., 0], q[..., 1], q[..., 2], q[..., 3]
    r = np.empty(q.shape[:-1] + (3, 3))
    r[..., 0, 0] = 1 - 2 * (y * y + z * z); r[..., 0, 1] = 2 * (x * y - z * w); r[..., 0, 2] = 2 * (x * z + y * w)
    r[..., 1, 0] = 2 * (x * y + z * w); r[..., 1, 1] = 1 - 2 * (x * x + z * z); r[..., 1, 2] = 2 * (y * z - x * w)
    r[..., 2, 0] = 2 * (x * z - y * w); r[..., 2, 1] = 2 * (y * z + x * w); r[..., 2, 2] = 1 - 2 * (x * x + y * y)
    return r


_PLANS: dict = {}


def get_plan(motion_file: str) -> dict:
    """Find the impact frame of the reference swing and where/how the ball must arrive."""
    key = os.path.abspath(motion_file)
    if key in _PLANS:
        return _PLANS[key]
    pj = os.environ.get("CRICKET_PLAN", "")
    if pj and os.path.exists(pj):
        import json
        pl = json.load(open(pj))
        for kk in ("p_imp", "fwd", "n", "src", "tgt"):
            if kk in pl:
                pl[kk] = np.array(pl[kk])
        _PLANS[key] = pl
        print("CRICKET PLAN (from calibration)", {x: (np.round(y, 3).tolist() if hasattr(y, "shape") else y) for x, y in pl.items()}, flush=True)
        return pl
    m = _orig_get_spec().compile()
    names = [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, i) for i in range(1, m.nbody)]
    iw, ip = names.index("right_wrist_yaw_link"), names.index("pelvis")
    d = np.load(motion_file)
    P, Q = d["body_pos_w"][:, iw].astype(np.float64), d["body_quat_w"][:, iw]
    R = _quat_to_mat(Q)
    S = P + np.einsum("tij,j->ti", R, np.array([BAT_POS[0], 0.0, SWEET]))
    V = np.zeros_like(S)
    V[2:-2] = (S[4:] - S[:-4]) / (4.0 / FPS)
    axis = R[:, :, 2]
    elev = np.degrees(np.arcsin(np.clip(axis[:, 2], -1, 1)))
    speed = np.linalg.norm(V, axis=1)
    ok = (elev < 22) & (S[:, 2] > 0.5)
    k = int(np.where(ok, speed, 0.0).argmax())
    fwd = _quat_to_mat(d["body_quat_w"][k, ip])[:, 0].copy()
    fwd[2] = 0
    fwd /= np.linalg.norm(fwd)
    a = axis[k]
    perp = lambda x: (x - (x @ a) * a) / max(np.linalg.norm(x - (x @ a) * a), 1e-6)
    vhat = V[k] / max(np.linalg.norm(V[k]), 1e-6)
    n = perp(vhat) + perp(fwd)
    if np.linalg.norm(n) < 0.3:
        n = perp(vhat)
    n /= np.linalg.norm(n)
    nl = R[k].T @ n
    alpha = math.atan2(-nl[0], nl[1])  # rotate the blade about the bat axis so its face normal = n
    flight = int(round(BALL_T * FPS))
    plan = dict(k=k, tl=k - flight, T=flight / FPS, p_imp=S[k], fwd=fwd, n=n, alpha=alpha,
                bat_speed=float(speed[k]), elev=float(elev[k]), frames=int(len(S)))
    _PLANS[key] = plan
    print("CRICKET PLAN", {x: (np.round(y, 3).tolist() if hasattr(y, "shape") else y) for x, y in plan.items()}, flush=True)
    return plan


def get_spec():
    spec = _orig_get_spec()
    plan = get_plan(os.environ["CRICKET_MOTION"])
    g = mujoco.mjtGeom
    bat = spec.body("right_wrist_yaw_link").add_body(name="bat", pos=list(BAT_POS))
    bat.add_geom(name="bat_handle", type=g.mjGEOM_CYLINDER, size=[0.017, 0.10, 0], pos=[0, 0, 0.06],
                 mass=0.2 * BAT_KG, contype=0, conaffinity=0, rgba=[0.1, 0.1, 0.1, 1])
    h = plan["alpha"] / 2
    bat.add_geom(name="bat_blade", type=g.mjGEOM_BOX, size=[0.055, 0.025, 0.23], pos=[0, 0, 0.39],
                 quat=[math.cos(h), 0, 0, math.sin(h)], mass=0.8 * BAT_KG,
                 contype=2, conaffinity=2, rgba=[1.0, 0.65, 0.1, 1],
                 solref=[0.01, SOLREF_ZETA])
    return spec


def ball_spec():
    spec = mujoco.MjSpec()
    b = spec.worldbody.add_body(name="ball")
    b.add_freejoint(name="ball_joint")
    b.add_geom(name="ball_geom", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R, 0, 0], mass=BALL_KG,
               contype=3, conaffinity=3, rgba=[0.85, 0.1, 0.1, 1], solref=[0.01, SOLREF_ZETA])
    b.add_geom(name="ball_vis", type=mujoco.mjtGeom.mjGEOM_SPHERE, size=[BALL_R * 1.8, 0, 0], mass=1e-4,
               contype=0, conaffinity=0, rgba=[1.0, 0.15, 0.1, 0.9])   # bigger, collision-free, only so it shows in videos
    return spec


g1c.get_spec = get_spec

# ---- everything below needs mjlab's tracking module ----
from mjlab.entity import EntityCfg  # noqa: E402
from mjlab.managers.observation_manager import ObservationTermCfg  # noqa: E402
from mjlab.managers.reward_manager import RewardTermCfg  # noqa: E402
from mjlab.sensor import ContactMatch, ContactSensorCfg  # noqa: E402
from mjlab.tasks.registry import register_mjlab_task  # noqa: E402
from mjlab.utils.spec_config import CollisionCfg  # noqa: E402
from mjlab.tasks.tracking.config.g1.env_cfgs import unitree_g1_flat_tracking_env_cfg  # noqa: E402
from mjlab.tasks.tracking.config.g1.rl_cfg import unitree_g1_tracking_ppo_runner_cfg  # noqa: E402
from mjlab.tasks.tracking.mdp import MotionCommandCfg  # noqa: E402
from mjlab.tasks.tracking.mdp.commands import MotionCommand  # noqa: E402
from mjlab.tasks.tracking.rl import MotionTrackingOnPolicyRunner  # noqa: E402
from mjlab.utils.lab_api.math import quat_apply, quat_apply_inverse  # noqa: E402


class CricketMotionCommand(MotionCommand):
    """Motion command that also feeds the ball: launched so that it reaches the bat's sweet spot
    on the reference frame of impact. Works for any start frame (reference state initialisation)."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.plan = get_plan(cfg.motion_file)
        pl, dev = self.plan, self.device
        self.ball = env.scene["ball"]
        self._p_imp = torch.tensor(pl["p_imp"], dtype=torch.float32, device=dev)
        src = np.array(pl.get("src", pl["n"]), dtype=np.float64)   # where the ball comes from (bowler); old plans: face normal
        src[2] = np.clip(src[2], -0.4, 0.4)
        src /= np.linalg.norm(src)
        self._fwd = torch.tensor(src, dtype=torch.float32, device=dev)   # unit vector: impact point -> ball source
        lat = np.array([-src[1], src[0], 0.0]); lat /= max(np.linalg.norm(lat), 1e-6)
        self._lat = torch.tensor(lat, dtype=torch.float32, device=dev)
        self._g = torch.tensor(G, dtype=torch.float32, device=dev)
        self.last_ts = torch.full((self.num_envs,), -10, dtype=torch.long, device=dev)
        self.hit_flag = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self.hit_step = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
        self.swing_q = torch.zeros(self.num_envs, device=dev)   # 0..1: was it a real swing at contact?

    def _ball_state(self, ids, tau_steps):
        n, dev = len(ids), self.device
        u = lambda: torch.rand(n, 1, device=dev) * 2 - 1
        T = self.plan["T"] + TJIT * JIT * u()
        tgt = (self._p_imp + self._env.scene.env_origins[ids] + self._lat * LJIT * JIT * u()
               + torch.tensor([0, 0, 1.0], device=dev) * VJIT * JIT * u())
        spd = BALL_SPEED + 0.5 * JIT * u()
        p0 = tgt + self._fwd * spd * T                       # ball starts out in front of the batter
        v0 = (tgt - p0) / T - 0.5 * self._g * T              # arrives at tgt after T (gravity included)
        tau = tau_steps.float().unsqueeze(-1) * self._env.step_dt
        pos = p0 + v0 * tau + 0.5 * self._g * tau * tau
        vel = v0 + self._g * tau
        quat = torch.zeros(n, 4, device=dev); quat[:, 0] = 1
        return torch.cat([pos, quat, vel, torch.zeros(n, 3, device=dev)], dim=-1)

    def _update_command(self, env_ids=None):
        super()._update_command(env_ids)
        ts = self.time_steps
        pl = self.plan
        jump = (ts != self.last_ts + 1) | (self._env.episode_length_buf == 0)
        self.last_ts = ts.clone()
        launch = (ts == pl["tl"]) & ~jump
        mid = jump & (ts >= pl["tl"]) & (ts < pl["k"])
        park = jump & ~mid
        fly = (launch | mid).nonzero(as_tuple=False).flatten()
        if fly.numel() > 0:
            self.ball.write_root_state_to_sim(self._ball_state(fly, ts[fly] - pl["tl"]), env_ids=fly)
        pk = park.nonzero(as_tuple=False).flatten()
        if pk.numel() > 0:
            st = torch.zeros(len(pk), 13, device=self.device)
            st[:, :3] = self._env.scene.env_origins[pk] - self._fwd * 6.0
            st[:, 2] = BALL_R
            st[:, 3] = 1
            self.ball.write_root_state_to_sim(st, env_ids=pk)
        reset_hit = fly if fly.numel() else None
        self.hit_flag[launch | mid | park] = False


@dataclasses.dataclass(kw_only=True)
class CricketMotionCommandCfg(MotionCommandCfg):
    def build(self, env):
        return CricketMotionCommand(self, env)


# ---- observations / rewards ----
def ball_pos_b(env, command_name="motion"):
    c = env.command_manager.get_term(command_name)
    rel = env.scene["ball"].data.root_link_pos_w - c.robot_anchor_pos_w
    return quat_apply_inverse(c.robot_anchor_quat_w, rel).clamp(-4, 4)


def ball_vel_b(env, command_name="motion"):
    c = env.command_manager.get_term(command_name)
    return quat_apply_inverse(c.robot_anchor_quat_w, env.scene["ball"].data.root_link_lin_vel_w).clamp(-15, 15)


def ball_contact(env, sensor_name="bat_ball"):
    d = env.scene[sensor_name].data
    if d.force_history is not None:
        hit = (torch.norm(d.force_history, dim=-1) > 0.5).any(dim=-1).any(dim=-1)
    else:
        hit = d.found.squeeze(-1) > 0
    c = env.command_manager.get_term("motion")
    first = hit & ~c.hit_flag
    c.hit_step[first] = env.episode_length_buf[first]
    c.swing_q[first] = (blade_speed(env)[first] / SWING_MIN).clamp(0, 1) ** 2
    c.hit_flag |= hit
    return hit.float()


def ball_exit_speed(env):
    c = env.command_manager.get_term("motion")
    sp = torch.norm(env.scene["ball"].data.root_link_lin_vel_w, dim=-1).clamp(0, EXIT_CAP) / EXIT_CAP
    active = c.hit_flag & ((env.episode_length_buf - c.hit_step) < EXIT_WIN)
    return sp * active.float() * c.swing_q


def ball_direction(env):
    """1 when the ball leaves towards plan["tgt"] (horizontal), 0 when it leaves the opposite way."""
    c = env.command_manager.get_term("motion")
    if "tgt" not in c.plan:
        return torch.zeros(env.num_envs, device=env.device)
    v = env.scene["ball"].data.root_link_lin_vel_w[:, :2]
    t = torch.tensor(c.plan["tgt"][:2], dtype=v.dtype, device=v.device)
    cos = (v * t).sum(-1) / (v.norm(dim=-1) * t.norm()).clamp(min=1e-6)
    moving = (v.norm(dim=-1) > 2.0).float()
    active = c.hit_flag & ((env.episode_length_buf - c.hit_step) < EXIT_WIN)
    return ((1 + cos) / 2) ** 3 * moving * active.float() * c.swing_q


def blade_speed(env):
    """Speed of the blade's sweet spot (m/s)."""
    rb = env.scene["robot"]
    ib = rb.body_names.index("bat")
    q = rb.data.body_link_quat_w[:, ib]
    r = quat_apply(q, torch.tensor([[0.0, 0.0, SWEET]], device=q.device).expand(q.shape[0], 3))
    v = rb.data.body_link_lin_vel_w[:, ib] + torch.cross(rb.data.body_link_ang_vel_w[:, ib], r, dim=-1)
    return torch.norm(v, dim=-1)


def blade_flick(env):
    """Penalty for whipping the bat faster than the video's swing."""
    return (blade_speed(env) - FLICK_CAP).clamp(min=0.0, max=10.0) / 5.0


def hands_track(env, command_name="motion"):
    """1 when both wrists are where the reference motion has them."""
    c = env.command_manager.get_term(command_name)
    ids = [list(c.cfg.body_names).index(n) for n in ("left_wrist_yaw_link", "right_wrist_yaw_link")]
    err = ((c.body_pos_relative_w[:, ids] - c.robot_body_pos_w[:, ids]) ** 2).sum(-1).mean(-1)
    return torch.exp(-err / 0.12 ** 2)


def make_cfg(play=False):
    cfg = unitree_g1_flat_tracking_env_cfg(play=play)
    cfg.scene.entities["ball"] = EntityCfg(spec_fn=ball_spec,
                                           init_state=EntityCfg.InitialStateCfg(pos=(0.0, -6.0, 0.05)))
    robot = cfg.scene.entities["robot"]       # the G1's own CollisionCfg zeroes unknown geoms: add the blade back
    robot.collisions = tuple(robot.collisions) + (CollisionCfg(
        geom_names_expr=("bat_blade",), contype=2, conaffinity=2, condim=3, priority=0,
        solref=(0.01, SOLREF_ZETA), disable_other_geoms=False),)
    cfg.scene.sensors = tuple(cfg.scene.sensors) + (ContactSensorCfg(
        name="bat_ball",
        primary=ContactMatch(mode="geom", pattern="bat_blade", entity="robot"),
        secondary=ContactMatch(mode="geom", pattern="ball_geom", entity="ball"),
        fields=("found", "force"), reduce="none", num_slots=1, history_length=4),)
    old = cfg.commands["motion"]
    cfg.commands["motion"] = CricketMotionCommandCfg(**{f.name: getattr(old, f.name) for f in dataclasses.fields(old)})
    for grp in ("actor", "critic"):                       # appended LAST on purpose
        cfg.observations[grp].terms["ball_pos"] = ObservationTermCfg(func=ball_pos_b, params={"command_name": "motion"})
        cfg.observations[grp].terms["ball_vel"] = ObservationTermCfg(func=ball_vel_b, params={"command_name": "motion"})
    if play:                                  # closer camera for the videos
        cfg.viewer.distance = 2.3
        cfg.viewer.elevation = 0.0
    cfg.rewards["ball_contact"] = RewardTermCfg(func=ball_contact, weight=W_HIT, params={"sensor_name": "bat_ball"})
    cfg.rewards["ball_exit_speed"] = RewardTermCfg(func=ball_exit_speed, weight=W_EXIT)
    cfg.rewards["ball_direction"] = RewardTermCfg(func=ball_direction, weight=W_DIR)
    for name, term in cfg.rewards.items():
        if name.startswith("motion_"):
            term.weight *= W_TRACK
    cfg.rewards["hands_track"] = RewardTermCfg(func=hands_track, weight=W_HANDS, params={"command_name": "motion"})
    cfg.rewards["blade_flick"] = RewardTermCfg(func=blade_flick, weight=-W_FLICK)
    return cfg


register_mjlab_task(
    task_id="Cricket-Tracking-G1",
    env_cfg=make_cfg(),
    play_env_cfg=make_cfg(play=True),
    rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
)
print("CRICKET TASK REGISTERED: bat", BAT_KG, "kg, ball", BALL_KG, "kg", BALL_SPEED, "m/s, jitter", JIT, flush=True)
