"""Plotting functions."""

import anndata
import matplotlib.axes
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
from scipy import stats


def plot_mito_content(adata: anndata.AnnData, mito_threshold: int, ax_obj: matplotlib.axes.Axes):
    """
    Plot the mitochondrial content.

    If the threshold is above the point mass, it is not too stringent.

    Parameters
    ----------
    adata: anndata.AnnData
        The anndata from which to plot.
    mito_threshold: int
        The mitochondrial threshold.
    ax_obj: matplotlib.axes.Axes
        Subplot ax where to plot.

    Returns
    -------
    None
    """
    # Scatter plot the mitochondrial content
    sc.pl.scatter(adata, x="total_counts", y="pct_counts_mt", ax=ax_obj, show=False)
    ax_obj.set_xlabel("Total UMI Counts (Library Size)")
    ax_obj.set_ylabel("Mitochondrial Gene Percentage (%)")
    ax_obj.set_title("Counts vs Mitochondrial Content")

    ax_obj.axhline(
        mito_threshold, color="red", linestyle="--", linewidth=2, label=f"{mito_threshold}% Threshold"
    )  # Add the threshold line


def plot_mad_treshold(adata: anndata.AnnData, nmads_threshold: int, ax_obj: matplotlib.axes.Axes):
    """
    Plot the total count and genes by counts scatter plot and the MAD thresholds.

    Parameters
    ----------
    adata: anndata.AnnData
        The anndata from which to plot.
    nmads_threshold: int
        The MAD threshold chosen.
    ax_obj: matplotlib.axes.Axes
        Subplot ax where to plot.

    Returns
    -------
    None
    """

    def _get_mad_limits(data, nmads):
        """Calculate the actual threshold values."""
        m = np.median(data)
        s = stats.median_abs_deviation(data)
        return m - nmads * s, m + nmads * s

    low_c, high_c = _get_mad_limits(adata.obs["log1p_total_counts"], nmads_threshold)
    low_g, high_g = _get_mad_limits(adata.obs["log1p_n_genes_by_counts"], nmads_threshold)

    # Plot genes vs counts
    sc.pl.scatter(adata, x="log1p_total_counts", y="log1p_n_genes_by_counts", ax=ax_obj, show=False)

    # Draw the threshold lines
    ax_obj.axvline(low_c, color="red", linestyle="--", label=f"{nmads_threshold}-MAD Limit")
    ax_obj.axvline(high_c, color="red", linestyle="--")
    ax_obj.axhline(low_g, color="red", linestyle="--")
    ax_obj.axhline(high_g, color="red", linestyle="--")

    ax_obj.set_xlabel("Log(Total UMI Counts)")
    ax_obj.set_ylabel("Log(Number of Genes)")
    ax_obj.set_title("Counts vs Genes")
    ax_obj.legend()


def plot_distribution_comparison(adatas_list: list[anndata.AnnData], names_list: list, covariate: str):
    """Plots a comparison of proportions.

    Parameters
    ----------
    adata_list: list[anndata.AnnData]
        The list of adata to compare.
    names_list: list
        The name of the adatas.
    covariate: "str"
        The covariate to compare between adatas.

    Returns
    -------
    None
    """
    data = []
    for adata, name in zip(adatas_list, names_list):
        counts = adata.obs[covariate].value_counts(normalize=True)
        for cat, prop in counts.items():
            data.append({"Dataset": name, covariate: cat, "Proportion": prop})

    df = pd.DataFrame(data)
    df["Dataset"] = pd.Categorical(df["Dataset"], categories=names_list, ordered=True)
    pivot_df = df.pivot(index="Dataset", columns=covariate, values="Proportion")

    pivot_df.plot(kind="bar", stacked=True, figsize=(6, 3), colormap="tab20")
    plt.title(f"Distribution of {covariate} across Splits")
    plt.ylabel("Proportion of Cells")
    plt.xticks(rotation=45)
    plt.legend(bbox_to_anchor=(1.05, 1), loc="upper left")
    plt.tight_layout()
    plt.show()


def plot_enrichment(hgnc_to_ensg: dict, reported_als_genes: list, ranked_ensg: list, ax_obj: matplotlib.axes.Axes):
    """
    Investigate if GeneFormer's ranking is enriching for ALS genes.

    Parameters
    ----------
    hgnc_to_ensg: dict
        The mapping from HGNC to ENSG in the dataset.
    reported_als_genes: list
        List of reported ALS genes (in HGNC).
    ranked_ensg: list
        Ranking list of ENSG genes in the dataset.
    ax_obj: matplotlib.axes.Axes
        Subplot ax where to plot.

    Returns
    -------
    None
    """
    # Map and find ranks
    als_ensg_ids = [hgnc_to_ensg[g] for g in reported_als_genes if g in hgnc_to_ensg]
    rank_lookup = {ensg: i for i, ensg in enumerate(ranked_ensg)}
    als_ranks = sorted([rank_lookup[ensg] for ensg in als_ensg_ids if ensg in rank_lookup])

    # Calculate enrichment percentage
    total_genes = len(ranked_ensg)
    als_count = len(als_ranks)
    enrichment_als = np.arange(1, als_count + 1) / als_count
    percent_of_total = np.array(als_ranks) / total_genes

    # Calculate AUC (1 - Mean Rank / Total Genes)
    auc_score = 1 - (np.mean(als_ranks) / total_genes)

    # Plotting
    ax_obj.plot([0, 1], [0, 1], color="black", linestyle="--", label="Random Chance", alpha=0.5)  # Random baseline
    ax_obj.step(  # ALS Enrichment curve
        percent_of_total,
        enrichment_als,
        where="post",
        color="#E63946",
        linewidth=2.5,
        label=f"ALS Gene Set (AUC: {auc_score:.3f})",
    )
    ax_obj.fill_between(percent_of_total, enrichment_als, percent_of_total, color="#E63946", alpha=0.1)
    ax_obj.vlines(percent_of_total, ymin=-0.02, ymax=0.02, color="black", alpha=0.4, linewidth=0.5)

    ax_obj.set_title("Enrichment of ALS Genes", fontsize=14, fontweight="bold")
    ax_obj.set_xlabel("Fraction of Total Ranked Genes", fontsize=12)
    ax_obj.set_ylabel("Fraction of ALS Genes Found", fontsize=12)
    ax_obj.legend(loc="upper left")
    ax_obj.grid(True, which="both", linestyle=":", alpha=0.5)
    ax_obj.set_xlim(0, 1)
    ax_obj.set_ylim(-0.05, 1.05)
