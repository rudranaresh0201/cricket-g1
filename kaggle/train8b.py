"""Train ONE policy on all three shots, in blocks; after every block print per-shot scores and save.
usage: python train8b.py --start start.pt --out result [--blocks 4 --iters 1500 --envs 4096 --hours 9 --per 64]
env: CRICKET_SHOTS, CRICKET_MOTION. Run from the mjlab folder, next to cricket_task8b.py."""
import argparse, glob, json, os, re, shutil, subprocess, sys, time
import torch
p = argparse.ArgumentParser()
p.add_argument("--start", required=True); p.add_argument("--out", required=True)
p.add_argument("--blocks", type=int, default=4); p.add_argument("--iters", type=int, default=1500)
p.add_argument("--envs", type=int, default=4096); p.add_argument("--hours", type=float, default=9)
p.add_argument("--per", type=int, default=64); p.add_argument("--save", type=int, default=250)
p.add_argument("--gate", type=int, default=2)   # after this block, give up if a shot still mostly falls
a = p.parse_args()
HERE = os.path.dirname(os.path.abspath(__file__))
LOGS = "logs/rsl_rl/g1_tracking"
out = os.path.abspath(a.out); os.makedirs(out, exist_ok=True)
run = lambda *x: [sys.executable, os.path.join(HERE, "cricket_run8b.py"), *x]

def evaluate(ck, tag, video=None):
    env = dict(os.environ, EVAL_JSON=f"{out}/scores_{tag}.json")
    r = subprocess.run(run("eval8b", ck, str(a.per), *([video] if video else [])), env=env, capture_output=True, text=True)
    lines = [l for l in r.stdout.splitlines() if l.startswith(("SCORE", "videos"))]
    if r.returncode or not lines:
        print(r.stdout[-3000:], r.stderr[-6000:]); raise SystemExit("evaluation failed")
    print(f"---- {tag} ----", *lines, sep="\n", flush=True)
    open(f"{out}/scores.txt", "a").write(f"---- {tag}\n" + "\n".join(lines) + "\n")

first = f"{LOGS}/2000-01-01_00-00-00"
os.makedirs(first, exist_ok=True); shutil.copy(a.start, first + "/model_start.pt")
load = ("2000-01-01_00-00-00", "model_start.pt")
ck = first + "/model_start.pt"
evaluate(ck, "before_training")
t0 = time.time()
for block in range(1, a.blocks + 1):
    spent = (time.time() - t0) / 3600
    if block > 1 and spent + spent / (block - 1) > a.hours:
        print(f"stopping: {spent:.1f} h used, next block would pass {a.hours} h"); break
    seen = set(glob.glob(f"{LOGS}/*"))
    log = f"{out}/train_block{block}.log"
    cmd = run("mjlab.scripts.train", "Cricket-Tracking-G1", "--env.commands.motion.motion-file", os.environ["CRICKET_MOTION"],
              "--env.scene.num-envs", str(a.envs), "--agent.max-iterations", str(a.iters), "--agent.logger", "tensorboard",
              "--agent.save-interval", str(a.save), "--agent.resume", "True", "--agent.load-run", load[0], "--agent.load-checkpoint", load[1])
    if not torch.cuda.is_available():          # laptop test
        cmd += ["--gpu-ids", "None"]
    t = time.time()
    proc = subprocess.Popen(cmd, stdout=open(log, "w"), stderr=subprocess.STDOUT)
    beat = time.time()
    while proc.poll() is None:                 # a progress line every 10 minutes
        time.sleep(20)
        if time.time() - beat > 600:
            beat = time.time()
            with open(log, "rb") as f:
                f.seek(max(0, os.path.getsize(log) - 20000)); tail = f.read().decode(errors="ignore")
            it = re.findall(r"Learning iteration (\d+/\d+)", tail); ln = re.findall(r"Mean episode length:\s*([\d.]+)", tail)
            print(f"   ... {(time.time()-t)/60:.0f} min, iteration {it[-1] if it else '?'}, episode length {ln[-1] if ln else '?'} steps", flush=True)
    rc = proc.returncode
    text = open(log).read()
    new = sorted(set(glob.glob(f"{LOGS}/*")) - seen)
    cks = sorted(glob.glob(new[-1] + "/model_*.pt"), key=lambda s: int(re.findall(r"model_(\d+)", s)[0])) if new else []
    print(f"block {block}: exit {rc}, {(time.time()-t)/60:.0f} min", flush=True)
    if rc or not cks:
        print(text[-6000:]); raise SystemExit("training failed")
    ck = cks[-1]; load = (os.path.basename(new[-1]), os.path.basename(ck))
    shutil.copy(ck, f"{out}/policy_block{block}.pt"); shutil.copy(ck, f"{out}/policy_latest.pt")
    for key in ("Mean reward", "Mean episode length", "Episode_Reward/ball_contact", "Episode_Reward/ball_direction", "Episode_Reward/sweet_near", "Episode_Reward/hands_track"):
        v = re.findall(re.escape(key) + r":\s*(-?[\d.]+)", text)
        if v:
            print(f"   {key}: first {v[0]}  last {v[-1]}")
    open(log.replace(".log", "_tail.log"), "w").write(text[-20000:]); os.remove(log)
    evaluate(ck, f"after_block{block}")
    S = json.load(open(f"{out}/scores_after_block{block}.json"))
    if all(s["passed"] for s in S.values()):
        print("all three shots pass: stopping early", flush=True); break
    falling = [n for n, s in S.items() if s["fell"] > 50]
    if block == a.gate and falling:
        print(f"STOPPING: {', '.join(falling)} still fall(s) more than half the time after {block} blocks. Do not spend more GPU; report this.", flush=True)
        break
evaluate(f"{out}/policy_latest.pt" if os.path.exists(f"{out}/policy_latest.pt") else ck, "final", video=f"{out}/videos")
print("done")
