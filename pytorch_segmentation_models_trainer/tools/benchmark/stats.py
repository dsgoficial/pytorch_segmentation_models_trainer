"""Friedman omnibus test and Nemenyi critical difference across datasets."""

import numpy as np
from scipy.stats import friedmanchisquare, studentized_range


def friedman_nemenyi(matrix, diagram, alpha=0.05):
    """Test paired model scores (rows=datasets) and plot mean ranks on rejection.

    Returns:
        Omnibus p-value and Nemenyi critical difference, or None when unavailable.
    """
    from matplotlib.figure import Figure

    n, k = matrix.shape
    if n < 2 or k < 3:
        return {"p_value": None, "critical_difference": None}
    p = (
        1.0
        if (matrix.nunique(axis=1) == 1).all()
        else float(friedmanchisquare(*matrix.to_numpy().T).pvalue)
    )
    cd = None
    if p < alpha:
        cd = float(
            studentized_range.ppf(1 - alpha, k, np.inf)
            * np.sqrt(k * (k + 1) / (12 * n))
        )
        ranks = matrix.rank(axis=1, ascending=False).mean().sort_values()
        fig = Figure(figsize=(7, max(3, 0.35 * k + 1)))
        ax = fig.subplots()
        ax.scatter(ranks, np.arange(k))
        ax.set_yticks(np.arange(k), ranks.index)
        ax.plot([1, 1 + cd], [k, k], "|-")
        ax.text(1, k + 0.1, f"CD = {cd:.2f}", va="bottom")
        ax.set_xlabel("Mean rank across datasets (lower is better)")
        fig.savefig(diagram, bbox_inches="tight")
    return {"p_value": p, "critical_difference": cd}
