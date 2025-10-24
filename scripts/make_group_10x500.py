"""Create a 10x500 group instance and save to data/group_10x500.npz
A entries are binary (0/1) and delta=2 is intended for use.
"""
import numpy as np
import os

os.makedirs(os.path.join(os.path.dirname(__file__), '..', 'data'), exist_ok=True)
# instance dimensions
m = 13
n = 500
# binary A and b for delta=2
rng = np.random.default_rng(seed=42)
A = rng.integers(0, 2, size=(m, n), dtype=np.int64)
b = rng.integers(0, 2, size=(m,), dtype=np.int64)
out_path = os.path.join(os.path.dirname(__file__), '..', 'data', 'group_13x500.npz')
np.savez_compressed(out_path, A=A, b=b)
print(f'Wrote instance to {out_path} with A.shape={A.shape} b.shape={b.shape}')
