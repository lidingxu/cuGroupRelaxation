"""Bellman-Ford / SSSP wrappers using cuGraph when available, NetworkX fallback.
"""
from typing import List, Tuple, Dict
import logging

logger = logging.getLogger(__name__)

# Try cuGraph first (GPU). Fall back to NetworkX if cuGraph isn't available.
try:
    import cudf
    import cugraph
    CUGRAPH_AVAILABLE = True
except Exception:
    CUGRAPH_AVAILABLE = False

try:
    import networkx as nx
    NX_AVAILABLE = True
except Exception:
    NX_AVAILABLE = False

if not (CUGRAPH_AVAILABLE or NX_AVAILABLE):
    raise ImportError('Require either cuGraph (cudf + cugraph) or networkx to run bellmanford; install one of them.')

# Log detected backend availability
logger.info("bellmanford: detected backends CUGRAPH_AVAILABLE=%s NX_AVAILABLE=%s", CUGRAPH_AVAILABLE, NX_AVAILABLE)


def run_bellman_ford(edges: List[Tuple[int, int, float]], src: int = 0) -> Dict[int, float]:
    """Run Bellman-Ford on explicit edge list (u,v,w). Returns distance dict.
    """
    logger.info("run_bellman_ford: running on %d edges src=%s (cuGraph=%s)", len(edges), src, CUGRAPH_AVAILABLE)
    if CUGRAPH_AVAILABLE:
        srcs = [e[0] for e in edges]
        dsts = [e[1] for e in edges]
        wts = [e[2] for e in edges]
        gdf = cudf.DataFrame({'src': srcs, 'dst': dsts, 'weight': wts})
        G = cugraph.Graph()
        logger.info("run_bellman_ford: building cuGraph with %d edges", len(edges))
        G.from_cudf_edgelist(gdf, source='src', destination='dst', edge_attr='weight', renumber=False)
        df = cugraph.bellman_ford(G, src)
        verts = df['vertex'].to_array()
        dists = df['distance'].to_array()
        logger.info("run_bellman_ford: cugraph returned %d distances", len(verts))
        return dict(zip(verts.tolist(), dists.tolist()))
    else:
        G = nx.DiGraph()
        for u, v, w in edges:
            G.add_edge(u, v, weight=float(w))
        logger.info("run_bellman_ford: using NetworkX with %d nodes/edges", G.number_of_nodes())
        dist = nx.single_source_bellman_ford_path_length(G, src, weight='weight')
        logger.info("run_bellman_ford: networkx returned %d distances", len(dist))
        return dist


def run_bellman_on_layers(bases: List[int], K: int, col_contribs: List[int], reachable: List[set], b_mod: int, max_add: int = 1, src_layer: int = 0):
    """Build layered digraph from bases/steps and run Bellman-Ford.

    Nodes are encoded as node_id = layer*K + residue.
    Edge from (i,r) -> (i+1,nxt) exists for add in [0..steps[i]] when nxt in reachable[i+1].
    Edge weight is the added multiplier `add` (so shorter paths prefer smaller additions).

    Returns (distances, paths) where distances maps node_id->distance and
    paths maps node_id->path_as_list_of_nodes (NetworkX output).
    """
    logger.info("run_bellman_on_layers: building layered graph n_cols=%d K=%d max_add=%d", len(col_contribs), K, max_add)
    n = len(col_contribs)
    G = nx.DiGraph()

    def nid(layer, residue):
        return int(layer) * int(K) + int(residue)

    # add edges between consecutive layers respecting reachable pruning
    for i in range(0, n):
        step = col_contribs[i]
        for r in range(K):
            if r not in reachable[i]:
                continue
            u = nid(i, r)
            for add in range(max_add + 1):
                nxt = (r + add * step) % K
                if nxt in reachable[i + 1]:
                    v = nid(i + 1, nxt)
                    G.add_edge(u, v, weight=float(add))
        if i % 50 == 0 or i < 5:
            logger.debug("run_bellman_on_layers: layer %d added edges so far nodes=%d edges=%d", i, G.number_of_nodes(), G.number_of_edges())

    src = nid(src_layer, 0)
    tgt = nid(n, b_mod)
    logger.info("run_bellman_on_layers: running Bellman-Ford src=%d tgt=%d", src, tgt)
    if CUGRAPH_AVAILABLE:
        # build cudf edgelist
        srcs = []
        dsts = []
        wts = []
        for u, v, data in G.edges(data=True):
            srcs.append(int(u))
            dsts.append(int(v))
            wts.append(float(data.get('weight', 1.0)))
        gdf = cudf.DataFrame({'src': srcs, 'dst': dsts, 'weight': wts})
        cG = cugraph.Graph()
        cG.from_cudf_edgelist(gdf, source='src', destination='dst', edge_attr='weight', renumber=False)
        df = cugraph.bellman_ford(cG, src)
        verts = df['vertex'].to_array()
        dists = df['distance'].to_array()
        # cugraph does not return paths; return distances and empty paths dict
        dist = dict(zip(verts.tolist(), dists.tolist()))
        paths = {}
        logger.info("run_bellman_on_layers: cugraph finished distances=%d", len(dist))
        return dist, paths
    else:
        # Run Bellman-Ford single-source shortest paths using NetworkX
        dist, paths = nx.single_source_bellman_ford(G, src, weight='weight')
        logger.info("run_bellman_on_layers: networkx finished distances=%d paths=%d", len(dist), len(paths) if paths is not None else 0)
        return dist, paths
