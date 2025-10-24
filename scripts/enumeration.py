"""Enumeration utilities for group-relaxation layered digraphs.
Functions:
 - backward_prune(bases, K, steps, b_mod)
 - count_paths(bases, K, steps, reachable)
 - enumerate_paths(bases, K, steps, reachable, limit)
"""
from typing import List, Tuple, Dict, Iterable
from collections import defaultdict, deque
import logging

logger = logging.getLogger(__name__)


def backward_prune(bases: List[int], K: int, col_contribs: List[int], b_mod: int, max_add: int = 1):
    """Return reachable residue sets per layer after backward sweep.

    bases: list of moduli per row (length m). K is product(bases).
    steps: list of integer step offsets for each layer (length n).
    b_mod: integer target residue in [0..K-1].
    """
    logger.info("backward_prune: starting backward prune n_cols=%d K=%d max_add=%d", len(col_contribs), K, max_add)
    n = len(col_contribs)
    reachable = [set() for _ in range(n + 1)]
    # sink layer: only residue b_mod is target
    reachable[n].add(b_mod)
    # sweep backward
    for i in range(n - 1, -1, -1):
        s = set()
        step = col_contribs[i]
        for r in range(K):
            for add in range(max_add + 1):
                nxt = (r + add * step) % K
                if nxt in reachable[i + 1]:
                    s.add(r)
                    break
        reachable[i] = s
        if i % 50 == 0 or i < 5:
            logger.debug("backward_prune: layer %d reachable_count=%d", i, len(s))
    logger.info("backward_prune: finished; reachable[0]=%d residues", len(reachable[0]))
    return reachable


def count_paths(bases: List[int], K: int, col_contribs: List[int], reachable: List[set], max_add: int = 1):
    """Count s-t paths in pruned DAG using DP. Returns integer count.
    """
    logger.info("count_paths: starting DP count n_cols=%d K=%d max_add=%d", len(col_contribs), K, max_add)
    n = len(col_contribs)
    dp = [defaultdict(int) for _ in range(n+1)]
    dp[0][0] = 1
    for i in range(0, n):
        step = col_contribs[i]
        for r, cnt in list(dp[i].items()):
            if r not in reachable[i]:
                continue
            for add in range(max_add + 1):
                nxt = (r + add * step) % K
                if nxt in reachable[i + 1]:
                    dp[i + 1][nxt] += cnt
        if i % 50 == 0 or i < 5:
            current_states = sum(len(d) for d in dp[:i+1])
            logger.debug("count_paths: after layer %d dp_states=%d", i, current_states)
    # sum counts at sink b_mod
    total = sum(dp[n].values())
    logger.info("count_paths: finished total_paths=%s", total)
    return total


def enumerate_paths(bases: List[int], K: int, col_contribs: List[int], reachable: List[set], max_add: int = 1, limit: int = 1000):
    """Enumerate s-t residue paths up to limit. Yields list of added multipliers per layer (a_i).
    Note: translates residues to local indices not performed here; caller should map residues to variable assignments.
    """
    logger.info("enumerate_paths: starting enumeration n_cols=%d K=%d limit=%d", len(col_contribs), K, limit)
    n = len(col_contribs)
    out = []

    def dfs(i, cur_r, path):
        if len(out) >= limit:
            return
        if i == n:
            out.append(path.copy())
            return
        if cur_r not in reachable[i]:
            return
        step = col_contribs[i]
        for add in range(max_add + 1):
            nxt = (cur_r + add * step) % K
            if nxt in reachable[i+1]:
                path.append(add)
                dfs(i+1, nxt, path)
                path.pop()

    dfs(0, 0, [])
    logger.info("enumerate_paths: finished enumeration found=%d (limit=%d)", len(out), limit)
    return out
