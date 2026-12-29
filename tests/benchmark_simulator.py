"""Time the Rust simulator against the NumPy version: python tests/benchmark_simulator.py

Set RAYON_NUM_THREADS=1 to limit Rust to one core.
"""

import os
from timeit import repeat

from test_scenarios import MODEL, run, simulate_in_python

PATHS = 1_000_000
SETTINGS = {"stress_probability": 0.3, "shock": [-0.1, 0.05], "quarters": 4}

rust = min(repeat(lambda: run(paths=PATHS, **SETTINGS), number=1, repeat=5))
numpy = min(
    repeat(lambda: simulate_in_python(**MODEL, **SETTINGS, paths=PATHS, seed=0), number=1, repeat=5)
)
threads = os.environ.get("RAYON_NUM_THREADS", "all")
print(f"{PATHS:,} paths, Rust threads: {threads}, fastest of 5 runs")
print(f"Rust {rust:.3f}s, NumPy {numpy:.3f}s, ratio {numpy / rust:.1f}x")
