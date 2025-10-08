"""Compare enumeration and bellman results on a group-relax instance.
Produces minimal-cost sequences from enumeration and compares to Bellman-Ford distances/paths.
"""
import sys
import numpy as np
import os
from graph_builder import build_from_instance
from enumeration import backward_prune, count_paths, enumerate_paths


def nid(layer, residue, K):
    return int(layer) * int(K) + int(residue)


def seq_cost(seq):
    return sum(int(x) for x in seq)


def reconstruct_adds_from_path(path_nodes, K, steps):
    # path_nodes are node ids: layer*K + residue
    adds = []
    for i in range(len(path_nodes)-1):
        u = path_nodes[i]
        v = path_nodes[i+1]
        r = u % K
        nxt = v % K
        step = steps[i]
        found = None
        for add in range(int(step)+1):
            if (r + add * step) % K == nxt:
                found = add
                break
        if found is None:
            # fallback: compute minimal nonnegative add solving congruence
            for add in range(0, K):
                if (r + add * step) % K == nxt:
                    found = add
                    break
        adds.append(found)
    return adds


def check_instance(npz_path, delta=2, enum_limit=10000):
    data = np.load(npz_path)
    A = data['A']
    b = data['b']
    bases, K, col_contribs, b_mod, max_add = build_from_instance(A, b, delta)
    reachable = backward_prune(bases, K, col_contribs, b_mod, max_add=max_add)
    enum_seqs = enumerate_paths(bases, K, col_contribs, reachable, max_add=max_add, limit=enum_limit)
    costs = [seq_cost(s) for s in enum_seqs]
    if len(costs) == 0:
        print('No enumeration sequences')
        return False
    min_cost = min(costs)
    min_seqs = [s for s, c in zip(enum_seqs, costs) if c == min_cost]
    print(f'Instance: {os.path.basename(npz_path)} n={A.shape[1]} K={K} enum_count={len(enum_seqs)} min_cost_enum={min_cost} minimizers_enum={len(min_seqs)}')
    # print enumerated sequences with costs (sorted), limit output for readability
    pairs = list(zip(enum_seqs, costs))
    pairs.sort(key=lambda x: x[1])
    print('Enumerated sequences (seq -> cost) [showing up to 50]:')
    for seq, c in pairs[:50]:
        print(seq, '->', c)

    # Run bellman
    try:
        from bellmanford import run_bellman_on_layers
    except Exception as e:
        print('Bellman unavailable:', e)
        return False

    dist, paths = run_bellman_on_layers(bases, K, col_contribs, reachable, b_mod, max_add=max_add)
    tgt = nid(A.shape[1], b_mod, K)
    if tgt not in dist:
        print('Bellman: target not reached')
        return False
    bellman_cost = dist[tgt]
    print('Bellman cost to target:', bellman_cost)
    # reconstruct adds if path available
    bellman_seq = None
    if paths and tgt in paths and paths[tgt]:
        adds = reconstruct_adds_from_path(paths[tgt], K, col_contribs)
        bellman_seq = adds
        print('Bellman seq adds:', adds)

    consistent = (int(bellman_cost) == int(min_cost))
    print('Consistent minimal cost:', consistent)
    if not consistent:
        print('Enum min examples:', min_seqs[:5])
    return consistent


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('npz')
    p.add_argument('--delta', type=int, default=2)
    args = p.parse_args()
    ok = check_instance(args.npz, delta=args.delta)
    if not ok:
        sys.exit(2)
    print('OK')
