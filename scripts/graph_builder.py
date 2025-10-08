"""Graph construction utilities for group relaxation problems.

Provides functions to compute bases, K, steps (column residue steps), and b_mod.
"""
from typing import List, Tuple
import math
import numpy as np


def build_from_instance(A: np.ndarray, b: np.ndarray, delta):
    """Given A (m x n), b (m,), and delta (int or list len m), return:
    bases, K, steps, b_mod
    - bases: list of length m
    - K: product(bases)
    - steps: list of length n where each entry is an integer step (mixed-radix index)
    - b_mod: integer target residue (mixed-radix index of b mod bases)
    """
    m, n = A.shape
    # allow scalar delta or list
    if isinstance(delta, int):
        bases = [int(delta)] * m
    else:
        if len(delta) != m:
            raise ValueError('delta length must equal number of rows m')
        bases = list(delta)

    K = int(math.prod(bases))
    # col_contribs: the mixed-radix index contributed by one unit of column j
    col_contribs = []
    for j in range(n):
        step_vec = [int(int(A[i, j]) % bases[i]) for i in range(m)]
        col_contribs.append(multi_to_index(step_vec, bases))
    b_vec = [int(int(b[i]) % bases[i]) for i in range(m)]
    b_mod = multi_to_index(b_vec, bases)
    # determine per-column max add from scalar delta if provided as int
    # If delta is scalar, interpret max_add = delta - 1 (so delta=2 => adds in {0,1}).
    if isinstance(delta, int):
        max_add = int(delta) - 1
    else:
        # default fallback
        max_add = 1
    return bases, K, col_contribs, b_mod, max_add


def multi_to_index(vec, bases):
    idx = 0
    mult = 1
    for v, b in zip(vec, bases):
        idx += (v % b) * mult
        mult *= b
    return idx


def index_to_multi(idx, bases):
    vec = []
    for b in bases:
        vec.append(idx % b)
        idx //= b
    return vec
