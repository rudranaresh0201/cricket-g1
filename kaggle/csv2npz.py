"""mjlab's csv_to_npz without Weights & Biases, saving where we ask. usage: python csv2npz.py in.csv out.npz [device]"""
import os, sys, numpy as np, torch
os.environ["WANDB_MODE"] = "disabled"
import wandb
class _R:
    def log_artifact(self, *a, **k): return None
    def link_artifact(self, *a, **k): return None
wandb.init = lambda *a, **k: _R(); wandb.finish = lambda *a, **k: None
_sv = np.savez; OUT = sys.argv[2]
np.savez = lambda f, *a, **k: _sv(OUT, *a, **k)
from mjlab.scripts import csv_to_npz as c
c.main(input_file=sys.argv[1], output_name="x", input_fps=30.0, output_fps=50.0, device=sys.argv[3] if len(sys.argv) > 3 else "cpu")
