"""Kinematic ball test: play each reference motion EXACTLY, throw balls at it, see hit rate and where they go.
  python calib8b.py search   -> picks impact frame and bat face angle per shot  (shots8b/calib.json)
  python calib8b.py check    -> 200 fresh balls per shot with the final motions (shots8b/shots.json)"""
import os, sys, json, math, pathlib
import numpy as np, mujoco

K = pathlib.Path(__file__).resolve().parent
SH = K / "shots8b"
NAMES = ["pull", "straight", "cover"]
BOWLER = 115.0                                            # deg, world: impact point -> bowler (all shots share one stance)
TARGET = {"pull": 185.0, "straight": 115.0, "cover": 65.0}  # leg side / back past the bowler / off side
hv = lambda h, z=0.0: np.array([math.cos(math.radians(h)), math.sin(math.radians(h)), z])
SRC = hv(BOWLER, 0.1) / np.linalg.norm(hv(BOWLER, 0.1))


def build():
    d = SH / "_dummy.json"; d.write_text(json.dumps({"alpha": 0.0, "shots": []}))
    os.environ.setdefault("CRICKET_SHOTS", str(d))
    sys.path.insert(0, str(K))
    import cricket_task8b as ct
    from mjlab.scene import Scene
    cfg = ct.make_cfg(play=True)
    m = Scene(cfg.scene, device="cpu").compile(); cfg.sim.mujoco.apply(m)
    return ct, m


class Player:
    def __init__(self):
        self.ct, m = build(); self.m = m; self.d = mujoco.MjData(m)
        nm = lambda t, i: mujoco.mj_id2name(m, t, i) or ""
        J = [i for i in range(m.njnt) if nm(mujoco.mjtObj.mjOBJ_JOINT, i).startswith("robot/")]
        free = [i for i in J if m.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE][0]
        hinge = [i for i in J if i != free]
        self.rq, self.rv = m.jnt_qposadr[free], m.jnt_dofadr[free]
        self.jq, self.jv = m.jnt_qposadr[hinge], m.jnt_dofadr[hinge]
        b = m.joint("ball/ball_joint").id
        self.bq, self.bv = m.jnt_qposadr[b], m.jnt_dofadr[b]
        self.blade, self.ball = m.geom("robot/bat_blade").id, m.geom("ball/ball_geom").id
        self.bat = m.body("robot/bat").id
        self.floor = {i for i in range(m.ngeom) if m.geom_bodyid[i] == 0}
        m.eq_active0[:] = 0                                # robot is moved by hand here

    def face(self, alpha):
        self.m.geom_quat[self.blade] = [math.cos(alpha / 2), 0, 0, math.sin(alpha / 2)]
        self.m.geom_sameframe[self.blade] = 0              # else MuJoCo ignores the new rotation

    def load(self, path):
        z = np.load(path)
        self.M = {k: z[k] for k in z.files}
        d, m = self.d, self.m
        S = []
        for t in range(len(self.M["joint_pos"])):
            self.set_robot(t, 0.0); mujoco.mj_kinematics(m, d)
            S.append(d.xpos[self.bat] + d.xmat[self.bat].reshape(3, 3) @ [0, 0, self.ct.SWEET])
        self.S = np.array(S)
        V = np.zeros_like(self.S); V[2:-2] = (self.S[4:] - self.S[:-4]) / (4 / 50)
        self.V = V
        self.speed = np.linalg.norm(V, axis=1)
        return self

    def set_robot(self, t, f):
        M, d = self.M, self.d
        t1 = min(t + 1, len(M["joint_pos"]) - 1)
        lerp = lambda key: (1 - f) * M[key][t] + f * M[key][t1]
        q = (1 - f) * M["body_quat_w"][t, 0] + f * M["body_quat_w"][t1, 0] * np.sign(M["body_quat_w"][t, 0] @ M["body_quat_w"][t1, 0])
        q /= np.linalg.norm(q)
        d.qpos[self.rq:self.rq + 3] = lerp("body_pos_w")[0]; d.qpos[self.rq + 3:self.rq + 7] = q
        d.qpos[self.jq] = lerp("joint_pos")
        R = np.zeros(9); mujoco.mju_quat2Mat(R, q)
        d.qvel[self.rv:self.rv + 3] = lerp("body_lin_vel_w")[0]
        d.qvel[self.rv + 3:self.rv + 6] = R.reshape(3, 3).T @ lerp("body_ang_vel_w")[0]
        d.qvel[self.jv] = lerp("joint_vel")

    def balls(self, n, seed, scale=1.0):
        r = np.random.default_rng(seed)
        ct = self.ct
        u = r.uniform(-1, 1, (n, 4)) * scale
        return [(ct.TJIT * a, ct.LJIT * b, ct.VJIT * c, 0.5 * e) for a, b, c, e in u]

    def throw(self, k, p_imp, jit):
        """-> (hit, out_velocity) for one ball"""
        ct, m, d = self.ct, self.m, self.d
        dt_, lat_, v_, spd_ = jit
        flight = int(round(ct.BALL_T * 50)); tl = k - flight
        lat = np.array([-SRC[1], SRC[0], 0]); lat /= np.linalg.norm(lat)
        T = flight / 50 + dt_
        tgt = p_imp + lat * lat_ + np.array([0, 0, v_])
        p0 = tgt + SRC * (ct.BALL_SPEED + spd_) * T
        v0 = (tgt - p0) / T - 0.5 * ct.G * T
        mujoco.mj_resetData(m, d)
        self.set_robot(tl, 0.0)
        d.qpos[self.bq:self.bq + 7] = [*p0, 1, 0, 0, 0]; d.qvel[self.bv:self.bv + 6] = [*v0, 0, 0, 0]
        hit_at = None
        last = min(k + 16, len(self.M["joint_pos"]) - 1)
        for t in range(tl, last):
            for j in range(4):
                self.set_robot(t, j / 4)
                mujoco.mj_step(m, d)
                if hit_at is None:
                    for c in range(d.ncon):
                        g = {int(d.contact[c].geom1), int(d.contact[c].geom2)}
                        if self.ball in g:
                            if self.blade in g: hit_at = t
                            elif not (g - {self.ball}) <= self.floor: return False, None    # hit the body first
                            else: return False, None
            if hit_at is not None and t - hit_at >= 3:
                return True, d.qvel[self.bv:self.bv + 3].copy()
        return hit_at is not None, d.qvel[self.bv:self.bv + 3].copy()

    def score(self, name, k, balls, p_imp=None):
        p = self.S[k] if p_imp is None else p_imp
        tgt = hv(TARGET[name])[:2]
        res = [self.throw(k, p, j) for j in balls]
        V = [v for h, v in res if h]
        hit = len(V) / len(balls)
        if not V:
            return dict(hit=0.0, err=180.0, elev=0.0, sp=0.0, within30=0.0)
        V = np.array(V); h = np.linalg.norm(V[:, :2], axis=1)
        err = np.degrees(np.arccos(np.clip((V[:, :2] @ tgt) / np.maximum(h, 1e-6), -1, 1)))
        return dict(hit=hit, err=float(err.mean()), elev=float(np.degrees(np.arctan2(V[:, 2], h)).mean()),
                    sp=float(np.linalg.norm(V, axis=1).mean()), within30=float((err < 30).sum() / len(balls)))


def cost(r, rel_speed):
    return r["err"] + 150 * (1 - r["hit"]) + max(0, r["elev"] - 35) + 1.5 * max(0, -r["elev"]) + 20 * (1 - rel_speed)


def search():
    P = Player(); quick, fine = P.balls(8, 1), P.balls(40, 2)
    ALPHAS = np.radians(np.arange(-90, 90, 10))
    out = {}
    for name in NAMES:
        P.load(SH / f"{name}.npz")
        vmax = P.speed[30:-20].max()
        tg = hv(TARGET[name])                              # downswing only: bat already moving towards the target
        ks = [k for k in range(30, len(P.S) - 20) if P.speed[k] >= 1.8 and P.V[k] @ tg >= 1.0 and 0.3 < P.S[k, 2] < 1.6]
        C = []
        for k in ks:
            for a in ALPHAS:
                P.face(a); r = P.score(name, k, quick)
                C.append((cost(r, min(P.speed[k] / 3.5, 1.0)), k, float(a)))
        C.sort()
        best = {}                                          # best refined (k) per face angle
        for _, k, a in C[:60]:
            P.face(a); r = P.score(name, k, fine)
            c = cost(r, min(P.speed[k] / 3.5, 1.0))
            if a not in best or c < best[a]["cost"]:
                best[a] = dict(cost=c, k=k, alpha=a, speed=float(P.speed[k]), **r)
        out[name] = dict(vmax=float(vmax), ks=[ks[0], ks[-1]], cands=sorted(best.values(), key=lambda x: x["cost"]))
        top = out[name]["cands"][:4]
        print(name, f"peak sweet-spot speed {vmax:.1f} m/s, frames tried {ks[0]}-{ks[-1]}")
        for x in top:
            print(f"   k={x['k']} face={math.degrees(x['alpha']):.0f} hit={x['hit']:.2f} err={x['err']:.0f} elev={x['elev']:.0f} exit={x['sp']:.1f} bat={x['speed']:.1f}", flush=True)
    # one bat (one face angle) for all shots: smallest total of cost + wrist roll needed
    wrap = lambda a: (a + math.pi / 2) % math.pi - math.pi / 2
    def total(a0):
        pick = {n: min(out[n]["cands"], key=lambda x: x["cost"] + 0.25 * abs(math.degrees(wrap(x["alpha"] - a0)))) for n in NAMES}
        return sum(pick[n]["cost"] + 0.25 * abs(math.degrees(wrap(pick[n]["alpha"] - a0))) for n in NAMES), pick
    a0 = min(ALPHAS, key=lambda a: total(a)[0])
    pick = total(a0)[1]
    res = dict(alpha=float(a0), shots={n: dict(pick[n], roll=wrap(pick[n]["alpha"] - a0)) for n in NAMES})
    json.dump(res, open(SH / "calib.json", "w"), indent=1)
    print("bat face", round(math.degrees(a0)), "deg;  wrist roll needed:", {n: round(math.degrees(res['shots'][n]['roll'])) for n in NAMES}, {n: res['shots'][n]['k'] for n in NAMES})


def final():
    """Keep frame and face angle from calib.json, nudge the point where the ball arrives, write shots.json + multi.npz."""
    C = json.load(open(SH / "calib.json")); P = Player(); P.face(C["alpha"])
    quick, fine = P.balls(16, 3), P.balls(60, 4)
    shots, start, parts = [], 0, []
    for name in NAMES:
        P.load(SH / f"{name}.npz"); k = C["shots"][name]["k"]
        tg = hv(TARGET[name]); side = np.cross(tg, [0, 0, 1.0])
        offs = [a * tg + b * side + np.array([0, 0, c]) for a in (-.08, -.04, 0, .04, .08) for b in (-.06, 0, .06) for c in (-.08, -.04, 0, .04, .08)]
        cand = []
        for off in offs:
            r = P.score(name, k, quick, P.S[k] + off); cand.append((cost(r, 1.0) + 50 * np.linalg.norm(off), len(cand), off))
        cand.sort(key=lambda x: x[0])
        best = min(cand[:8], key=lambda x: cost(P.score(name, k, fine, P.S[k] + x[2]), 1.0))[2]
        n = len(P.M["joint_pos"]); flight = int(round(P.ct.BALL_T * 50)); peak = float(P.speed[30:-20].max())
        shots.append(dict(name=name, start=start, end=start + n, k=k, tl=k - flight, T=flight / 50, p_imp=(P.S[k] + best).tolist(),
                          offset=best.tolist(), src=SRC.tolist(), tgt=hv(TARGET[name]).tolist(), bat_speed=float(P.speed[k]),
                          swing_min=min(2.5, 0.7 * float(P.speed[k])), flick_cap=max(5.0, 1.15 * peak)))
        start += n; parts.append(P.M)
        print(f"{name}: k={k} ball point moved by {np.round(best, 2).tolist()} m, bat {P.speed[k]:.1f} m/s, flick cap {shots[-1]['flick_cap']:.1f}", flush=True)
    json.dump(dict(alpha=C["alpha"], shots=shots), open(SH / "shots.json", "w"), indent=1)
    np.savez(SH / "multi.npz", fps=parts[0]["fps"], **{key: np.concatenate([p[key] for p in parts]) for key in parts[0] if key != "fps"})


def check(path="shots.json", n=200, seed=77, scale=1.0):
    S = json.load(open(SH / path))
    P = Player(); P.face(S["alpha"])
    for s in S["shots"]:
        P.load(SH / f"{s['name']}.npz")
        r = P.score(s["name"], s["k"], P.balls(n, seed, scale), np.array(s["p_imp"]))
        print(f"{s['name']:9s} reference motion alone: hit {100*r['hit']:.0f}%  aim error {r['err']:.0f} deg  within 30 deg {100*r['within30']:.0f}%  elevation {r['elev']:.0f}  exit {r['sp']:.1f} m/s  bat {P.speed[s['k']]:.1f} m/s", flush=True)


if __name__ == "__main__":
    {"search": search, "final": final, "check": check, "wide": lambda: check(seed=88, scale=1.3)}[sys.argv[1]]()
