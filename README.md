# Cricket with a Unitree G1: three shots from phone videos (simulation)

I filmed three cricket shots on my phone and trained a Unitree G1 to play them in simulation.
One policy plays all three: **pull, straight drive, cover drive**.

![The G1 playing the three shots](media/three_shots.gif)

**Simulation only. Nothing here has run on a real robot.**

## Results

128 balls per shot, with a random height (±10 cm), side position (±6 cm) and arrival time (±40 ms). The balls are slow
throws, 5 m/s (about 18 km/h).

| | Pull | Straight drive | Cover drive |
|---|---|---|---|
| Balls hit | 100% | 100% | 100% |
| Mean direction error | 8° | 8° | 19° |
| Balls sent within 30° of the target | 98% | 93% | 94% |
| Ball speed off the bat (m/s) | 16.0 | 11.5 | 14.6 |
| Falls | 0% | 0% | 0% |

Before the last training run, the same policy (which had only learned the pull) hit 7% on the pull, hit nothing on the
other two shots, and fell every time on them.

**One pass mark set before training was missed:** the left hand drifts up to 3.3 cm from its place on the handle.

Full numbers: [`results/`](results/).

## How it works

1. **Video to body motion.** [GVHMR](https://github.com/zju3dv/GVHMR) turns each phone clip into 3D human motion.
2. **Human to robot.** [GMR](https://github.com/YanjieZe/GMR) retargets it onto the G1 (`scripts/h2_retarget.py`).
3. **The bat.** The bat is found in each video frame and its direction fitted (`kaggle/bat_track.py`, `bat3d.py`,
   `batfit.py`). Only the arms are then adjusted so both hands stay on the handle (`twohand_ik.py`).
4. **Motion tracking with RL.** PPO in [mjlab](https://github.com/mujocolab/mjlab), in the style of
   [DeepMimic](https://arxiv.org/abs/1804.02717) and [BeyondMimic](https://arxiv.org/abs/2508.08241): the robot is
   rewarded for moving like the reference.
5. **The ball.** A ball is added, with rewards for hitting it and sending it the right way.
6. **One policy, three shots.** The observation gets the ball's position and velocity and which shot to play
   (`cricket_task8b.py`, `train8b.py`). Trained on a free Kaggle T4.

## What is in this repo

| Folder | What |
|---|---|
| `kaggle/` | the final task, training and scoring code |
| `kaggle/earlier_steps/` | earlier stages: body tracking, then one shot with a ball |
| `scripts/` | retargeting from GVHMR output to the G1 |
| `show/` | replaying the policy and rendering it in Blender |
| `results/` | scores before and after the last training run |

This is the code as it was used, not a packaged tool. The videos, motion files, trained weights and SMPL/SMPL-X body
models are **not** included (the body models have their own licence), so it does not run as cloned. The pinned mjlab
version is in `kaggle/make_step8b.py`.

## Limits

- Simulation only. The balls are slow and arrive close to the moment the swing expects them.
- The policy is told the ball's position and velocity exactly; it does not use a camera.
- It copies three particular swings; it does not invent new shots.

## Credits

Built on GVHMR, GMR and mjlab. Written with [Claude Code](https://claude.com/claude-code).
