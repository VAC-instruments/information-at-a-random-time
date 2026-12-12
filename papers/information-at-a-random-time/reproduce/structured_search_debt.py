"""The search debt of a declared hypothesis tree.

An analyst who walks one root-to-leaf path of a tree of choices and reports its leaf can declare two audit priors. The
example is a single-cell analysis: a clustering resolution, a cluster, a cell type within it, a differentially expressed
gene, and a pathway of the gene. A flat prior u over the L leaves assigns every report the search debt log L. A
structured prior q, uniform over the branches at each node, assigns the report

    K(path) = sum_j log b_j(path),

with b_j the number of branches at the j-th node of its path. On a balanced tree the two agree, since prod_j b_j = L. On
an unbalanced tree the structured debt is smaller on paths through narrow nodes and larger on paths through wide ones.

For an analyst whose reported leaf has the law p, the mean structured debt satisfies

    E_p[K] - log L = KL(p || q) - KL(p || u).

A uniform walk over the leaves (p = u) has a mean debt above the flat one, by KL(u || q). An analyst who walks by the
structured prior itself (p = q) has a mean debt below it, by KL(q || u).

The script builds one unbalanced tree, with 2,448 leaves, and enumerates its paths. It computes the flat debt, the range
of the structured debt, and its mean under a uniform walk and under a walk that prefers wide nodes, with the identity
above for both walks, and the balanced case, where the two debts agree. The seed fixes the tree, whose widths are drawn from a menu per
level. Everything else is an exact enumeration.

Run from the folder of the README:

    python reproduce/structured_search_debt.py [--outdir DIR]

Outputs: reproduce/structured_search_debt_results.json, and the figure structured-search-debt (pdf and png) in figures/,
or in DIR with --outdir DIR.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SEED = 21922
# The widths of the tree, level by level. Level 0 is the choice of the clustering
# resolution. The widths at deeper levels are drawn per node from these menus, so the
# tree is unbalanced.
LEVEL_MENUS = {
    "resolution": [3],
    "cluster": [4, 6, 9, 12],
    "cell_type": [1, 1, 2, 3, 5],
    "de_gene": [2, 4, 8, 15, 30],
    "pathway": [1, 2, 3, 6],
}
LEVELS = list(LEVEL_MENUS)


def build_tree(rng: np.random.Generator) -> list[list[int]]:
    """Branching factors, level by level: widths[j] has one width per node at level j."""
    widths = [[LEVEL_MENUS["resolution"][0]]]
    for lvl in LEVELS[1:]:
        n_parents = sum(widths[-1])
        widths.append(list(rng.choice(LEVEL_MENUS[lvl], size=n_parents)))
    return widths


def enumerate_paths(widths: list[list[int]]) -> np.ndarray:
    """All root-to-leaf paths as arrays of the branching faced at each level."""
    paths = [[]]  # the branching faced so far, one list per node of the current level, in order
    for w in widths:
        paths = [[*faced, int(b)] for faced, b in zip(paths, w, strict=True) for _ in range(int(b))]
    return np.array(paths, dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", default=None, help="where the figure goes (default: figures/)")
    args = ap.parse_args()
    here = Path(__file__).resolve().parent
    outdir = Path(args.outdir) if args.outdir else here.parent / "figures"
    outdir.mkdir(parents=True, exist_ok=True)

    t0 = time.time()
    rng = np.random.default_rng(SEED)
    widths = build_tree(rng)
    paths = enumerate_paths(widths)
    n_leaves = paths.shape[0]
    k_flat = float(np.log(n_leaves))
    k_struct = paths_log = np.log(paths).sum(axis=1)

    # A width-seeking analyst follows the wider branch preferentially: weight each
    # leaf by the product of the widths it faced. Computed in log space; on this tree
    # the largest product is 32,400, far inside float64's range.
    logw = paths_log
    p_width = np.exp(logw - logw.max())
    p_width /= p_width.sum()
    p_unif = np.full(n_leaves, 1.0 / n_leaves)

    # The structured prior over leaves is q(leaf) = 1 / prod_j b_j, which sums to 1
    # over the tree; the flat prior is u = 1/L. For any analyst leaf-law p,
    #   E_p[K_struct] - K_flat = KL(p || q) - KL(p || u),
    # since E_p[log 1/q] = H(p) + KL(p||q) and log L = H(p) + KL(p||u). Under a uniform walk
    # this is KL(u || q) >= 0.
    logq = -paths_log
    def _kl(p: np.ndarray, logr: np.ndarray) -> float:
        nz = p > 0
        return float(np.sum(p[nz] * (np.log(p[nz]) - logr[nz])))
    ident = {}
    for name, p in (("uniform_walk", p_unif), ("width_seeking_walk", p_width)):
        lhs = float(p @ k_struct) - k_flat
        rhs = _kl(p, logq) - _kl(p, np.full(n_leaves, -k_flat))
        ident[name] = {"lhs_mean_excess_nats": lhs, "rhs_kl_difference_nats": rhs,
                       "abs_residual": abs(lhs - rhs)}

    # The balanced case at the same leaf count: every width is the same.
    depth = paths.shape[1]
    b_bal = n_leaves ** (1.0 / depth)
    k_struct_balanced = depth * np.log(b_bal)

    out = {
        "experiment": "structured_search_debt",
        "seed": SEED,
        "levels": LEVELS,
        "n_leaves": int(n_leaves),
        "depth": int(depth),
        "k_flat_nats": k_flat,
        "k_structured_mean_uniform_walk_nats": float(p_unif @ k_struct),
        "k_structured_mean_width_seeking_walk_nats": float(p_width @ k_struct),
        "k_structured_min_nats": float(k_struct.min()),
        "k_structured_max_nats": float(k_struct.max()),
        "balanced_tree_identity": {
            "k_flat_nats": k_flat,
            "k_structured_nats": float(k_struct_balanced),
            "abs_residual": float(abs(k_flat - k_struct_balanced)),
        },
        "excess_identity": ident,
        "wall_s": time.time() - t0,
    }

    plt.rcParams.update({"font.size": 9, "axes.labelsize": 8.5, "figure.dpi": 200,
                         "pdf.fonttype": 42, "savefig.dpi": 200, "axes.grid": False})
    REF = "#555555"
    fig, ax = plt.subplots(figsize=(6.2, 3.4))
    lo, hi = k_struct.min(), k_struct.max()
    bins = np.linspace(lo - 0.2, hi + 0.2, 40)
    ax.hist(k_struct, bins=bins, weights=p_unif, color="#56B4E9", alpha=0.75,
            label="uniform walk over leaves")
    ax.hist(k_struct, bins=bins, weights=p_width, color="#E69F00", alpha=0.6,
            label="width-seeking walk")
    ax.axvline(k_flat, color=REF, ls="--", lw=1.2)
    ax.annotate(f"flat prior charges {k_flat:.2f} nats\non every path",
                xy=(k_flat, ax.get_ylim()[1] * 0.86), xytext=(-8, 0), ha="right",
                textcoords="offset points", fontsize=7.5, color=REF)
    ax.set_xlabel("search debt charged to the realized path (nats)")
    ax.set_ylabel("probability")
    ax.legend(frameon=False, loc="upper left", fontsize=7.5)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(outdir / f"structured-search-debt.{ext}")
    plt.close(fig)

    (here / "structured_search_debt_results.json").write_text(json.dumps(out, indent=2))
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
