"""usage: python cricket_run8b.py <mjlab module> <args...>   (needs env CRICKET_SHOTS and CRICKET_MOTION)"""
import sys, runpy
sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import cricket_task8b  # noqa: F401  (patches the G1 + registers Cricket-Tracking-G1)
mod = sys.argv[1]
sys.argv = [mod] + sys.argv[2:]
runpy.run_module(mod, run_name="__main__")
