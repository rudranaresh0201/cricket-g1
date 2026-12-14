"""Cricket task 8b for mjlab: ONE policy, THREE shots (pull, straight, cover), both hands on the bat.

Env vars: CRICKET_SHOTS = shots.json (bat face angle + per-shot clip range, impact frame, ball target, direction),
CRICKET_MOTION = the three reference motions joined into one npz (same order as in shots.json).
Import BEFORE mjlab's scripts (see cricket_run8b.py). Registers "Cricket-Tracking-G1".
Observations = tracking task + ball position, ball velocity, shot one-hot (appended LAST, so older weights can be widened).
"""
import dataclasses
import json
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
W_DIR = float(os.environ.get("W_DIR", "25"))        # reward for sending the ball towards the shot's target direction
W_NEAR = float(os.environ.get("W_NEAR", "20"))      # sweet spot meets the ball around the impact frame
SWING_MIN = float(os.environ.get("SWING_MIN", "2.5"))   # m/s: ball rewards shrink if the blade was slower than this at contact
W_HANDS = float(os.environ.get("W_HANDS", "3"))       # keep both hands where the video has them
W_TRACK = float(os.environ.get("W_TRACK", "1.5"))     # multiplier on the imitation rewards
SOLREF_ZETA = float(os.environ.get("BALL_ZETA", "0.25"))  # lower = bouncier
FPS = 50
SWEET = 0.35          # m along the bat from the bat origin: where we aim the ball
BAT_POS = (0.10, 0.0, 0.0)
GRIP_Z = -0.09                     # where the left palm holds the handle (bat frame), below the right hand
PALM = (0.10, 0.0, 0.0)            # left palm in the left wrist frame
HANDS = int(os.environ.get("TWO_HANDS", "1"))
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


def shots() -> dict:
    return json.load(open(os.environ["CRICKET_SHOTS"]))


def get_spec():
    spec = _orig_get_spec()
    alpha = shots()["alpha"]
    g = mujoco.mjtGeom
    bat = spec.body("right_wrist_yaw_link").add_body(name="bat", pos=list(BAT_POS))
    bat.add_geom(name="bat_handle", type=g.mjGEOM_CYLINDER, size=[0.017, 0.14, 0], pos=[0, 0, 0.02],
                 mass=0.2 * BAT_KG, contype=0, conaffinity=0, rgba=[0.1, 0.1, 0.1, 1])
    h = alpha / 2
    bat.add_geom(name="bat_blade", type=g.mjGEOM_BOX, size=[0.055, 0.025, 0.23], pos=[0, 0, 0.39],
                 quat=[math.cos(h), 0, 0, math.sin(h)], mass=0.8 * BAT_KG,
                 contype=2, conaffinity=2, rgba=[1.0, 0.65, 0.1, 1],
                 solref=[0.01, SOLREF_ZETA])
    if HANDS:   # the left palm is physically tied to the handle
        bat.add_site(name="bat_grip", pos=[0, 0, GRIP_Z], size=[0.008, 0.008, 0.008])
        spec.body("left_wrist_yaw_link").add_site(name="bat_palm", pos=list(PALM), size=[0.008, 0.008, 0.008])
        spec.add_equality(name="two_hands", type=mujoco.mjtEq.mjEQ_CONNECT, objtype=mujoco.mjtObj.mjOBJ_SITE,
                          name1="bat_grip", name2="bat_palm", solref=[0.02, 1.0])
        parts = ("wrist_roll_link", "wrist_pitch_link", "wrist_yaw_link")     # two hands on one handle may touch
        for a in parts:
            for b in parts:
                spec.add_exclude(bodyname1="left_" + a, bodyname2="right_" + b)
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

# the solver's "hit max iterations" notices come every step while a robot is falling and would bury the log
import mujoco_warp as _mjw                                   # noqa: E402
from mjlab.sim.sim import SimulationCfg as _SimCfg            # noqa: E402
_apply_wp_opt = _SimCfg.apply_wp_opt


def _quiet_wp_opt(self, wp_opt):
    _apply_wp_opt(self, wp_opt)
    wp_opt.warn_overflow = int(wp_opt.warn_overflow) & ~int(_mjw.OverflowType.ITERATIONS | _mjw.OverflowType.LS_ITERATIONS)


_SimCfg.apply_wp_opt = _quiet_wp_opt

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
    """Reference motion = the three shots back to back. The clip an env is in follows from its frame number,
    so nothing extra has to be stored. A ball is launched to reach that shot's impact point on its impact frame."""

    def __init__(self, cfg, env):
        self.play_mode = cfg.sampling_mode == "start"
        if self.play_mode:                 # env i always plays shot i % 3 from its first frame
            cfg.sampling_mode = "uniform"
        super().__init__(cfg, env)
        S, dev = shots()["shots"], self.device
        self.n_shots = len(S)
        self.names = [s["name"] for s in S]
        flt = lambda x: torch.tensor(np.array(x, dtype=np.float64), dtype=torch.float32, device=dev)
        lng = lambda x: torch.tensor(x, dtype=torch.long, device=dev)
        for key in ("start", "end", "k", "tl"):
            setattr(self, "c_" + key, lng([s[key] for s in S]))
        assert int(self.c_end[-1]) == self.motion.time_step_total, "shots.json does not match the motion file"
        for key in ("T", "p_imp", "swing_min", "flick_cap"):
            setattr(self, "c_" + key, flt([s[key] for s in S]))
        src = np.array([s["src"] for s in S], dtype=np.float64)        # impact point -> where the ball comes from
        src /= np.linalg.norm(src, axis=1, keepdims=True)
        lat = np.stack([-src[:, 1], src[:, 0], 0 * src[:, 0]], 1); lat /= np.linalg.norm(lat, axis=1, keepdims=True)
        tgt = np.array([s["tgt"][:2] for s in S], dtype=np.float64); tgt /= np.linalg.norm(tgt, axis=1, keepdims=True)
        self.c_src, self.c_lat, self.c_tgt = flt(src), flt(lat), flt(tgt)
        self.ball = env.scene["ball"]
        self._g = flt(G)
        self.last_ts = torch.full((self.num_envs,), -10, dtype=torch.long, device=dev)
        self.hit_flag = torch.zeros(self.num_envs, dtype=torch.bool, device=dev)
        self.hit_step = torch.zeros(self.num_envs, dtype=torch.long, device=dev)
        self.swing_q = torch.zeros(self.num_envs, device=dev)   # 0..1: was it a real swing at contact?

    def clip(self, ids=slice(None)):
        return torch.bucketize(self.time_steps[ids], self.c_end, right=True).clamp(max=self.n_shots - 1)

    def local_step(self):
        return self.time_steps - self.c_start[self.clip()]

    def _uniform_sampling(self, env_ids):
        if not self.play_mode:
            return super()._uniform_sampling(env_ids)
        self.time_steps[env_ids] = self.c_start[env_ids % self.n_shots]

    def _ball_state(self, ids, tau_steps):
        n, dev, c = len(ids), self.device, self.clip(ids)
        u = lambda: torch.rand(n, 1, device=dev) * 2 - 1
        T = self.c_T[c].unsqueeze(-1) + TJIT * JIT * u()
        tgt = (self.c_p_imp[c] + self._env.scene.env_origins[ids] + self.c_lat[c] * LJIT * JIT * u()
               + torch.tensor([0, 0, 1.0], device=dev) * VJIT * JIT * u())
        spd = BALL_SPEED + 0.5 * JIT * u()
        p0 = tgt + self.c_src[c] * spd * T                   # ball starts out towards the bowler
        v0 = (tgt - p0) / T - 0.5 * self._g * T              # arrives at tgt after T (gravity included)
        tau = tau_steps.float().unsqueeze(-1) * self._env.step_dt
        pos = p0 + v0 * tau + 0.5 * self._g * tau * tau
        vel = v0 + self._g * tau
        quat = torch.zeros(n, 4, device=dev); quat[:, 0] = 1
        return torch.cat([pos, quat, vel, torch.zeros(n, 3, device=dev)], dim=-1)

    def _update_command(self, env_ids=None):
        # same as MotionCommand._update_command, except a clip ends at its own last frame
        ids = slice(None) if env_ids is None else env_ids
        end = self.c_end[self.clip(ids)]
        self.time_steps[ids] += 1
        over = self.time_steps[ids] >= end
        done = over.nonzero(as_tuple=False).flatten() if env_ids is None else env_ids[over]
        if done.numel() > 0:
            self._resample_command(done)
        if self._pending_forward:
            self._pending_forward = False
            self._env.sim.forward()
        self.update_relative_body_poses()
        if env_ids is None and self.cfg.sampling_mode == "adaptive":
            self.bin_failed_count = (self.cfg.adaptive_alpha * self._current_bin_failed
                                     + (1 - self.cfg.adaptive_alpha) * self.bin_failed_count)
            self._current_bin_failed.zero_()
        # ---- ball
        ts, c = self.time_steps, self.clip()
        local = ts - self.c_start[c]
        tl, k = self.c_tl[c], self.c_k[c]
        jump = (ts != self.last_ts + 1) | (self._env.episode_length_buf == 0)
        self.last_ts = ts.clone()
        launch = (local == tl) & ~jump
        mid = jump & (local >= tl) & (local < k)
        park = jump & ~mid
        fly = (launch | mid).nonzero(as_tuple=False).flatten()
        if fly.numel() > 0:
            self.ball.write_root_state_to_sim(self._ball_state(fly, (local - tl)[fly]), env_ids=fly)
        pk = park.nonzero(as_tuple=False).flatten()
        if pk.numel() > 0:
            st = torch.zeros(len(pk), 13, device=self.device)
            st[:, :3] = self._env.scene.env_origins[pk] - self.c_src[c[pk]] * 6.0
            st[:, 2] = BALL_R
            st[:, 3] = 1
            self.ball.write_root_state_to_sim(st, env_ids=pk)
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


def shot_id(env, command_name="motion"):
    c = env.command_manager.get_term(command_name)
    return torch.nn.functional.one_hot(c.clip(), c.n_shots).float()


def ball_contact(env, sensor_name="bat_ball"):
    d = env.scene[sensor_name].data
    if d.force_history is not None:
        hit = (torch.norm(d.force_history, dim=-1) > 0.5).any(dim=-1).any(dim=-1)
    else:
        hit = d.found.squeeze(-1) > 0
    c = env.command_manager.get_term("motion")
    first = hit & ~c.hit_flag
    c.hit_step[first] = env.episode_length_buf[first]
    c.swing_q[first] = (blade_speed(env)[first] / c.c_swing_min[c.clip()[first]]).clamp(0, 1) ** 2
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
    v = env.scene["ball"].data.root_link_lin_vel_w[:, :2]
    t = c.c_tgt[c.clip()]
    cos = (v * t).sum(-1) / v.norm(dim=-1).clamp(min=1e-6)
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
    c = env.command_manager.get_term("motion")
    return (blade_speed(env) - c.c_flick_cap[c.clip()]).clamp(min=0.0, max=10.0) / 5.0


def sweet_pos(env):
    rb = env.scene["robot"]
    ib = rb.body_names.index("bat")
    q = rb.data.body_link_quat_w[:, ib]
    return rb.data.body_link_pos_w[:, ib] + quat_apply(q, torch.tensor([[0.0, 0.0, SWEET]], device=q.device).expand(q.shape[0], 3))


def sweet_near(env):
    """Around the impact frame, bring the middle of the bat to the ball (1 once it has been hit)."""
    c = env.command_manager.get_term("motion")
    win = (c.local_step() - c.c_k[c.clip()]).abs() <= 3
    d2 = ((sweet_pos(env) - env.scene["ball"].data.root_link_pos_w) ** 2).sum(-1)
    return torch.where(c.hit_flag, torch.ones_like(d2), torch.exp(-d2 / 0.15 ** 2)) * win.float()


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
        cfg.observations[grp].terms["shot"] = ObservationTermCfg(func=shot_id, params={"command_name": "motion"})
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
    cfg.rewards["sweet_near"] = RewardTermCfg(func=sweet_near, weight=W_NEAR)
    return cfg


register_mjlab_task(
    task_id="Cricket-Tracking-G1",
    env_cfg=make_cfg(),
    play_env_cfg=make_cfg(play=True),
    rl_cfg=unitree_g1_tracking_ppo_runner_cfg(),
    runner_cls=MotionTrackingOnPolicyRunner,
)
print("CRICKET TASK REGISTERED: bat", BAT_KG, "kg, ball", BALL_KG, "kg", BALL_SPEED, "m/s, jitter", JIT, flush=True)
