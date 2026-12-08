
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.ticker import NullFormatter      # no topo, junto com os outros imports




LABELS = {"s2_d": "s²_d", "sigma_r": "σ_r", "rho": "ρ", "lam": "λ"}
FREE = ["s2_d", "sigma_r", "rho", "lam"]


def plot_recovery(res, title, save_to=None):
    """True vs. estimated, one panel per free parameter; fits at a bound marked in red."""
    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    for ax, p in zip(axes, FREE):
        x = res[f"true_{p}"]
        y = res[f"est_{p}"]
        if f"at_bound_{p}" in res.columns:
            at = res[f"at_bound_{p}"].astype(bool)
        else:
            at = pd.Series(False, index=res.index)

        ax.scatter(x[~at], y[~at], color="tab:blue", alpha=0.7, s=25, label="estimate")
        ax.scatter(x[at], y[at], color="tab:red", marker="x", s=40, label="at bound")
        lo, hi = x.min(), x.max()
        ax.plot([lo, hi], [lo, hi], color="gray", linestyle="--", linewidth=1)

        r = np.corrcoef(x, y)[0, 1]
        n_at = int(at.sum())
        ax.set_title(f"{LABELS[p]}   r = {r:.2f}" + (f"   ({n_at} at bound)" if n_at else ""))
        ax.set_xlabel("true")
        ax.set_ylabel("estimated")

    axes[0].set_xscale("log")
    axes[0].set_yscale("log")
    axes[0].xaxis.set_minor_formatter(NullFormatter())
    axes[0].yaxis.set_minor_formatter(NullFormatter())
    handles, leg_labels = axes[2].get_legend_handles_labels()
    fig.legend(handles, leg_labels, loc="lower center", ncol=2, bbox_to_anchor=(0.5, -0.08))
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    if save_to is not None:
        fig.savefig(save_to, dpi=150, bbox_inches="tight")
    plt.show()


def plot_correlations(res, title, save_to=None):
    """Spearman correlations between estimated parameters, as a heatmap."""
    est = res[[f"est_{p}" for p in FREE]]
    est.columns = [LABELS[p] for p in FREE]
    corr = est.corr(method="spearman")

    fig, ax = plt.subplots(figsize=(5, 4.2))
    im = ax.imshow(corr, cmap="RdBu_r", vmin=-1, vmax=1)
    ax.set_xticks(range(len(FREE)))
    ax.set_yticks(range(len(FREE)))
    ax.set_xticklabels(corr.columns)
    ax.set_yticklabels(corr.columns)
    for i in range(len(FREE)):
        for j in range(len(FREE)):
            v = corr.iloc[i, j]
            ax.text(j, i, f"{v:.2f}", ha="center", va="center",
                    color="white" if abs(v) > 0.6 else "black")
    fig.colorbar(im, ax=ax, label="Spearman correlation")
    ax.set_title(title)
    fig.tight_layout()
    if save_to is not None:
        fig.savefig(save_to, dpi=150, bbox_inches="tight")
    plt.show()


def recovery_table(results):
    """results: dict name -> res. One row per design: recovery r per parameter, rho-lam correlation, fits at bound."""
    rows = []
    for name, res in results.items():
        row = {"design": name}
        for p in FREE:
            row[f"r_{p}"] = round(np.corrcoef(res[f"true_{p}"], res[f"est_{p}"])[0, 1], 2)
        row["rho~lam (Spearman)"] = round(res["est_rho"].corr(res["est_lam"], method="spearman"), 2)
        row["n at bound"] = int(res[[c for c in res.columns if c.startswith("at_bound")]].any(axis=1).sum())
        rows.append(row)
    return pd.DataFrame(rows)