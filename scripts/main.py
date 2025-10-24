"""Main driver to run group-relax enumeration on a given instance.
Usage: import and call run_instance(npz_path, delta=2, enum_limit=1000)
"""
import os
import numpy as np
import os
import sys
import logging
# Make local scripts/ directory importable when executed as a script
script_dir = os.path.dirname(os.path.abspath(__file__))
if script_dir not in sys.path:
    sys.path.insert(0, script_dir)
from graph_builder import build_from_instance
from bellmanford import run_bellman_on_layers
from enumeration import backward_prune, count_paths, enumerate_paths


def run_instance(npz_path: str, delta: int = 2, enum_limit: int = 1000, results_dir='results', mode: str = 'all', backend: str = 'cpu'):
    data = np.load(npz_path)
    A = data['A']
    b = data['b']
    n = A.shape[1]
    bases, K, col_contribs, b_mod, max_add = build_from_instance(A, b, delta)
    reachable = backward_prune(bases, K, col_contribs, b_mod, max_add=max_add)
    total = None
    paths = None
    bellman = None
    if mode in ('count', 'enum', 'all'):
        total = count_paths(bases, K, col_contribs, reachable, max_add=max_add)
    if mode in ('enum', 'all'):
        paths = enumerate_paths(bases, K, col_contribs, reachable, max_add=max_add, limit=enum_limit)
    if mode in ('bellman', 'all'):
        # import bellmanford lazily so other modes still work when bellman dependencies are missing
        bellman = run_bellman_on_layers(bases, K, col_contribs, reachable, b_mod, max_add=max_add, backend=backend)
    os.makedirs(results_dir, exist_ok=True)
    out = {
        'instance': os.path.basename(npz_path),
        'n': n,
        'K': int(K),
        'path_count_est': int(total) if total is not None else None,
        'enumerated': len(paths) if paths is not None else None,
        'bellman_has_result': bellman is not None,
        'bellman_build_time': bellman[1] if bellman is not None else None,
        'bellman_alg_time': bellman[2] if bellman is not None else None,
    }
    np.savez_compressed(os.path.join(results_dir, out['instance'] + '.summary.npz'), **out)
    return out


if __name__ == '__main__':
    import argparse
    # configure basic logging so library debug/info messages are visible
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(name)s: %(message)s')
    p = argparse.ArgumentParser()
    p.add_argument('npz')
    p.add_argument('--delta', type=int, default=2)
    p.add_argument('--limit', type=int, default=1000)
    p.add_argument('--mode', choices=['prune', 'count', 'enum', 'bellman', 'all'], default='all')
    p.add_argument('--backend', choices=['gpu', 'cpu'], default='cpu')
    args = p.parse_args()
    res = run_instance(args.npz, delta=args.delta, enum_limit=args.limit, mode=args.mode, backend=args.backend)
    print(res)
