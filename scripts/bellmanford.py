"""Bellman-Ford / SSSP wrappers using cuGraph when available, NetworkX fallback.
"""
from typing import List, Tuple, Dict
import logging
import time

logger = logging.getLogger(__name__)

import networkx as nx
# Log detected backend availability


def run_bellman_ford(edges: List[Tuple[int, int, float]], src: int = 0, backend: str = 'cpu') -> Dict[int, float]:
    """Run Bellman-Ford on explicit edge list (u,v,w). Returns distance dict.
    """
    logger.info("run_bellman_ford: running on %d edges src=%s backend=%s", len(edges), src, backend)
    G = nx.DiGraph()
    for u, v, w in edges:
        G.add_edge(u, v, weight=float(w))
    logger.info("run_bellman_ford: using NetworkX with %d nodes/edges", G.number_of_nodes())
    # time the NX call
    t0 = time.perf_counter()
    if backend == 'gpu':
        dist = nx.single_source_bellman_ford_path_length(G, src, weight='weight', backend='cugraph')
    else:
        dist = nx.single_source_bellman_ford_path_length(G, src, weight='weight')
    t1 = time.perf_counter()
    logger.info("run_bellman_ford: networkx returned %d distances (nx_time=%.6fs)", len(dist), t1 - t0)
    return dist


def run_bellman_on_layers(bases: List[int], K: int, col_contribs: List[int], reachable: List[set], b_mod: int, max_add: int = 1, src_layer: int = 0, backend : str = 'cpu'):
    """Build layered digraph from bases/steps and run Bellman-Ford.

    Nodes are encoded as node_id = layer*K + residue.
    Edge from (i,r) -> (i+1,nxt) exists for add in [0..steps[i]] when nxt in reachable[i+1].
    Edge weight is the added multiplier `add` (so shorter paths prefer smaller additions).

    Returns (distances, paths) where distances maps node_id->distance and
    paths maps node_id->path_as_list_of_nodes (NetworkX output).
    """
    logger.info("run_bellman_on_layers: building layered graph n_cols=%d K=%d max_add=%d backend=%s", len(col_contribs), K, max_add, backend)
    n = len(col_contribs)
    G = nx.DiGraph()

    def nid(layer, residue):
        return int(layer) * int(K) + int(residue)

    # add edges between consecutive layers respecting reachable pruning
    t_build_start = time.perf_counter()
    edges = []
    for i in range(n):
        step = col_contribs[i]
        next_reach = reachable[i+1]
        for r in reachable[i]:
            u = i*K + r
            for add in range(max_add + 1):
                nxt = (r + add * step) % K
                if nxt in next_reach:
                    v = (i+1)*K + nxt
                    edges.append((u, v, float(add)))
    # add once
    if edges:
        G.add_weighted_edges_from(edges)

    src = nid(src_layer, 0)
    tgt = nid(n, b_mod)
    t_build_end = time.perf_counter()

    build_time = t_build_end - t_build_start
    logger.info("run_bellman_on_layers: running Bellman-Ford src=%d tgt=%d", src, tgt)
    # Run Bellman-Ford single-source shortest paths using NetworkX and measure its time
    t_alg_start = time.perf_counter()
    if backend == 'gpu':
        paths = nx.shortest_path(G, src, weight='weight', backend='cugraph')
    else:
        paths = nx.shortest_path(G, src, weight='weight')
    t_alg_end = time.perf_counter()
    alg_time = t_alg_end - t_alg_start
    return paths, build_time, alg_time
