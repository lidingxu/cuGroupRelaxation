## cuGroupRelaxation — running Bellman-Ford

This repository contains utilities for building layered graphs for group-relaxation problems
and running Bellman-Ford (single-source shortest paths) using either RAPIDS/cuGraph (GPU)
or NetworkX (CPU fallback).

Prerequisites
- Python 3.8+
- `numpy` (required)
- `networkx` (CPU fallback)
- Optional GPU backend: `cudf` + `cugraph` (install via RAPIDS for a matching CUDA version)

See `requirements.txt` for a minimal list and notes about RAPIDS packages.

Running `bellmanford.py`

`bellmanford.py` exposes functions used by other scripts. To run a small example or to invoke
your own driver script that imports `bellmanford`, create a Python entrypoint that loads your
instance data and calls the functions `run_bellman_ford` or `run_bellman_on_layers`.

Example: run a Python driver via Slurm `sbatch`

Below is an example `sbatch` command that runs a Python script under a conda environment.
Adjust the conda environment name, paths, job resources, and the Python script/arguments to your setup.

```bash
sbatch --job-name=test_job \
  --ntasks=1 --cpus-per-task=1 --partition=gpu \
  --gres=gpu:a40:1 --mem=10G --time=00:10:00 \
  --output=outputs/test.out --error=outputs/test.err \
  --wrap="conda run -n rapids python3 scripts/main.py data/toy_group.npz --mode bellman --backend gpu"
```

Notes
- If you want GPU acceleration, install RAPIDS (cudf + cugraph) that matches your CUDA version.
  These packages are commonly installed with `conda` from the `rapidsai` channel.
- The repository already includes a `requirements.txt` with minimal CPU/GPU notes. Use it as a base.

nx-cugraph (GPU-accelerated NetworkX)

`nx-cugraph` is a NetworkX backend that provides GPU acceleration for many NetworkX
algorithms. By installing and enabling `nx-cugraph`, you can often get large speedups
without changing your existing NetworkX code. To enable auto-configuration set the
environment variable `NX_CUGRAPH_AUTOCONFIG=True` before running your program.

Example timed demo (user-provided)

```python
import pandas as pd
import networkx as nx

url = "https://data.rapids.ai/cugraph/datasets/cit-Patents.csv"
df = pd.read_csv(url, sep=" ", names=["src", "dst"], dtype="int32")
G = nx.from_pandas_edgelist(df, source="src", target="dst")

%time result = nx.betweenness_centrality(G, k=10)
```

Timed results (example):

Without nx-cugraph:

CPU times: user 7min 36s, sys: 5.22 s, total: 7min 41s
Wall time: 7min 41s

With nx-cugraph auto-configured (NX_CUGRAPH_AUTOCONFIG=True):

CPU times: user 4.14 s, sys: 1.13 s, total: 5.27 s
Wall time: 5.32 s

This demonstrates the potential speedup for algorithms like betweenness centrality when
nx-cugraph dispatches heavy work to the GPU.

Creating a small driver (example)

Create `scripts/bellmanford_driver.py` with the following minimal example to load an instance
and run the layered Bellman-Ford routine (this driver is only illustrative):

```python
import numpy as np
from scripts.graph_builder import build_from_instance
from scripts.bellmanford import run_bellman_on_layers

def main():
    data = np.load('data/toy_group.npz')
    A = data['A']
    b = data['b']
    delta = int(data.get('delta', 2))
    bases, K, col_contribs, b_mod, max_add = build_from_instance(A, b, delta)
    reachable = [set(range(K)) for _ in range(len(bases) + 1)]  # simple reachable fallback
    dist, paths = run_bellman_on_layers(bases, K, col_contribs, reachable, b_mod, max_add=max_add)
    print('Found', len(dist), 'distances')

if __name__ == '__main__':
    main()
```

If you want, I can add this driver file and an sbatch-ready example script to the repository.

Slurm `sbatch` example (run Bellman mode)

Below is a concrete `sbatch` example that follows the style of your sample and runs the repository `main` driver
in `bellman` mode on a given `.npz` instance file. Adjust resource flags, environment name, and file paths as needed.

```bash
sbatch --job-name=bellman_job \
  --ntasks=1 --cpus-per-task=1 --partition=gpu \
  --gres=gpu:a40:1 --mem=10G --time=01:00:00 \
  --output=outputs/bellman.out --error=outputs/bellman.err \
  --wrap="conda run -n pdlp python3 scripts/main.py data/toy_group.npz --mode bellman --delta 2 --limit 1000"
```

This runs `scripts/main.py` (which will lazily import `bellmanford`) and saves a summary in the `results/` directory.

If you prefer a custom driver that directly calls `run_bellman_on_layers` or prints more detailed outputs, I can add
`scripts/bellmanford_driver.py` to the repo and provide a ready-to-submit `sbatch` wrapper script.
