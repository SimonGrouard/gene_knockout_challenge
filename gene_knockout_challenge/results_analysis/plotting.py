"""Plotting the results."""

import anndata
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scanpy as sc
import seaborn as sns


def plot_propagation_impact(
    gene_list: list,
    perturbed_genes: list,
    delta: np.array,
    labels_to_show: int = 20,
    to_plot: bool = True,
) -> pd.DataFrame:
    """
    Plot the impact of the perturbations' propagations.

    Parameters
    ----------
    gene_list: list
        The full list of genes.
    perturbed_genes: list
        The genes that were perturbed.
    delta: np.array
        The propagation result (average shift in gene expression).
    labels_to_show: int
        The number of genes to show on the plot.
    to_plot: bool
        Whether to plot (if True), or only return the top indirect genes (if False).

    Returns
    -------
    top_indirect: pd.DataFrame
        The most indrectly shifted genes during propagation.
    """
    df = pd.DataFrame({"gene": gene_list, "shift": delta, "abs_shift": np.abs(delta)})

    df["type"] = "Indirect perturbation"
    df.loc[df["gene"].isin(perturbed_genes), "type"] = "Direct perturbation"

    # All perturbations subplot
    if to_plot:
        _, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 10))
        sns.scatterplot(
            data=df,
            x="gene",
            y="shift",
            hue="type",
            palette={"Indirect perturbation": "lightgrey", "Direct perturbation": "crimson"},
            ax=ax1,
            s=60,
            alpha=0.7,
        )
        for _, row in df[df["type"] == "Direct perturbation"].iterrows():
            ax1.text(row["gene"], row["shift"], f" {row['gene']}", color="crimson", weight="bold", ha="left", va="top")
        ax1.set_title("All perturbations")
        ax1.set_xticks([])

    # The indirect perturbations
    indirect_df = df[df["type"] == "Indirect perturbation"].copy()
    top_indirect = indirect_df.nlargest(labels_to_show, "abs_shift")
    if to_plot:
        sns.scatterplot(
            data=indirect_df, x="gene", y="shift", color="royalblue", alpha=0.4, ax=ax2, label="Network Response"
        )
        for _, row in top_indirect.iterrows():
            ax2.text(row["gene"], row["shift"], f" {row['gene']}", fontsize=9, weight="bold", ha="left", va="bottom")
        ripple_limit = indirect_df["abs_shift"].max() * 1.2  # zoom to see small shifts
        ax2.set_ylim(-ripple_limit, ripple_limit)
        ax2.axhline(0, color="black", linewidth=0.8, linestyle="--")
        ax2.set_title("Indirect perturbations")
        ax2.set_xticks([])
        plt.tight_layout()
        plt.show()

    return top_indirect


def plot_pca_umap(
    adata_train: anndata.AnnData, adata_test: anndata.AnnData, color_columns: list = ["cell_type", "condition"]
):
    """
    Generate PCA and UMAP plots from GeneFormer embeddings.

    Parameters:
    -----------
    adata_train : anndata.AnnData
        The train AnnData object to fit the PCA and UMAP.
    adata_test: anndata.AnnData
        The test AnnData to plot.
    color_columns : list
        List of columns from adata.obs to use for coloring the plots.

    Returns
    -------
    None
    """
    if "condition" in adata_test.obs.columns:
        condition_map = {"SALS": "#ff9999", "PN": "#99ff99", "Perturbed": "#0000ff"}
        adata_test.obs["condition"] = adata_test.obs["condition"].astype("category")
        categories = adata_test.obs["condition"].cat.categories
        adata_test.uns["condition_colors"] = [condition_map[cat] for cat in categories]

    # Fit on train
    sc.tl.pca(adata_train, n_comps=50)
    sc.pp.neighbors(
        adata_train,
        n_neighbors=15,
        use_rep="X",
        # use_rep="X_pca",
        metric="cosine",
        random_state=42,
    )
    sc.tl.umap(adata_train, min_dist=0.1, random_state=42)

    # Project on test
    sc.tl.ingest(adata_test, adata_train, obs="condition")

    # Plotting
    sc.pl.pca(
        adata_test,
        color=color_columns,
        size=10,
        title=[f"PCA: {c}" for c in color_columns],
        dimensions=[(0, 1)],
        show=True,
    )
    sc.pl.umap(
        adata_test, color=color_columns, size=10, title=[f"UMAP: {c}" for c in color_columns], frameon=False, show=True
    )


def plot_perturbation(adata_train: anndata.AnnData, adata_test: anndata.AnnData):
    """
    Plot the perturbations on the PCA and UMAP.

    Parameters:
    -----------
    adata_train : anndata.AnnData
        The train AnnData object to fit the PCA and UMAP.
    adata_test: anndata.AnnData
        The test AnnData to plot.

    Returns
    -------
    None
    """
    # Setup Colors
    condition_map = {"SALS": "#ff9999", "PN": "#99ff99", "Perturbed": "#0000ff"}
    adata_test.obs["condition"] = adata_test.obs["condition"].astype("category")
    categories = adata_test.obs["condition"].cat.categories
    adata_test.uns["condition_colors"] = [condition_map.get(cat, "#777777") for cat in categories]

    # Fit on train
    sc.tl.pca(adata_train, n_comps=50)
    sc.pp.neighbors(adata_train, n_neighbors=15, use_rep="X", metric="cosine", random_state=42)
    sc.tl.umap(adata_train, min_dist=0.1, random_state=42)

    # Project test data
    sc.tl.ingest(adata_test, adata_train)

    # Plotting Loop for PCA and UMAP
    sizes = [50 if c == "Perturbed" else 20 for c in adata_test.obs["condition"]]
    for basis in ["pca", "umap"]:
        _, ax = plt.subplots(figsize=(10, 8))

        # Scatter plot
        sc.pl.embedding(
            adata_test,
            basis=basis,
            color="condition",
            size=sizes,
            ax=ax,
            show=False,
            frameon=False,
            sort_order=True,
            title=f"{basis.upper()}: SALS Rescue Perturbations",
        )

        # Add Gene labels
        if "perturbed_gene" in adata_test.obs.columns:
            mask = adata_test.obs["condition"] == "Perturbed"
            coords = adata_test.obsm[f"X_{basis}"][mask]
            genes = adata_test.obs["perturbed_gene"][mask].values
            for i, gene in enumerate(genes):
                ax.text(coords[i, 0], coords[i, 1], str(gene), fontsize=8, fontweight="bold", ha="center", va="bottom")

        plt.show()
