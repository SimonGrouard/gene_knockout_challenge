"""Investigate data utils."""

import os
import pickle
from collections import defaultdict
from pathlib import Path

import anndata
import numpy as np
import pandas as pd
from datasets import Dataset
from loguru import logger
from scipy import stats


ALS_CURATED_DIR = Path(os.environ.get("ALS_CURATED_DIR", "~/Desktop/code")).expanduser()
ALS_CURATED_FILE = "counts_combined_filtered_BA4_sALS_PN.h5ad"
ALS_CURATED_PATH = ALS_CURATED_DIR / ALS_CURATED_FILE


def is_outlier(adata: anndata.AnnData, nmads_threshold: int, mito_threshold: int) -> pd.Series:
    """
    Filter the counts and genes based on the median absolute deviation (MAD) and mitochondrial content.

    Parameters
    ----------
    adata: anndata.AnnData
        The input anndata.
    nmads_threshold: int
        The number of MADs to use as a threshold.
    mito_threshold: int
        The mitochondrial threshold.

    Returns
    -------
    is_outlier: pd.Series
        The outlier column to filter out.
    """
    is_outlier = pd.Series(False, index=adata.obs.index, name="is_outlier", dtype=bool)
    for p_id in adata.obs["Sample_ID"].unique():
        is_sample = adata.obs["Sample_ID"] == p_id
        sample_obs = adata.obs[is_sample]

        # Filter the counts and genes based on MAD
        def _get_mad_mask(data, nmads):
            median = np.median(data)
            mad = stats.median_abs_deviation(data)
            return (data < median - nmads * mad) | (data > median + nmads * mad)

        outlier_counts = _get_mad_mask(sample_obs["log1p_total_counts"], nmads_threshold)
        outlier_genes = _get_mad_mask(sample_obs["log1p_n_genes_by_counts"], nmads_threshold)

        # Filter based on mitchondrial contant
        outlier_mt = sample_obs["pct_counts_mt"] >= mito_threshold

        combined_outliers = outlier_counts | outlier_genes | outlier_mt
        is_outlier.loc[is_sample] = combined_outliers

    return is_outlier


def cramers_v(contingency_table: pd.DataFrame) -> float:
    """Compute Cramér's V, the average deviation per observation.

    Parameters
    ----------
    contingency_table: pd.DataFrame
        The contingency table.

    Returns
    -------
    v: float
        Cramér's V
    """
    chi2 = stats.chi2_contingency(contingency_table)[0]
    n = contingency_table.sum().sum()
    phi2 = chi2 / n
    r, k = contingency_table.shape
    v = np.sqrt(phi2 / min(k - 1, r - 1))
    return v


def rank_genes(geneformer_dataset: Dataset, dataset_name: str = "") -> list:
    """
    Rank genes using GeneFormer's tokenizer result.

    Parameters
    ----------
    geneformer_dataset: Dataset
        The result of the GeneFormer tokenizer.
    dataset_name: str
        The name of the dataset from which to rank genes.

    Results
    -------
    ranked_ensg_names: list
        Ranked list of ENSG names (higher is better ranked).

    Raises
    ------
    FileNotFoundError
        If the GeneFormer token dict is not found.
    """
    file_dir = Path(__file__).resolve().parents[1]
    dataset_name = f"{dataset_name}.txt"
    # In case the ranking was already pre-computed
    if dataset_name != "" and (file_dir / "gene_lists" / dataset_name).exists():
        logger.info(f"Loading already pre-computed ranked gene list:\n{file_dir / 'gene_lists' / dataset_name}")
        with open(file_dir / "gene_lists" / dataset_name, "r") as f:
            ranked_ensg_names = [line.strip() for line in f]
        return ranked_ensg_names

    # Load GeneFormer's token dictionary
    geneformer_token_dict_path = file_dir / "gene_lists" / "geneformer_token_dict.pkl"
    if not geneformer_token_dict_path.exists():
        raise FileNotFoundError(f"GeneFormer token dict not found: {geneformer_token_dict_path}")
    with open(geneformer_token_dict_path, "rb") as f:
        gene_token_dict = pickle.load(f)

    # Map tokens positions to their names
    token_positions = defaultdict(list)
    for cell in geneformer_dataset:
        ids = cell["input_ids"]
        for idx, token in enumerate(ids):
            token_positions[token].append(idx)

    # Calculate average rank per token
    avg_ranks = {token: np.mean(pos) for token, pos in token_positions.items()}

    # Sort by average position (higher = better ranked)
    special_tokens = {0, 1, 2, 3}  # filter out Geneformer special tokens (0:pad, 1:mask, 2:cls, 3:eos)
    sorted_tokens = sorted([t for t in avg_ranks if t not in special_tokens], key=lambda t: avg_ranks[t])

    # Map back to ENSG names
    inv_gene_token_dict = {v: k for k, v in gene_token_dict.items()}
    ranked_ensg_names = [inv_gene_token_dict[token] for token in sorted_tokens]

    # Save ranked list
    if dataset_name != "" and not (file_dir / "gene_lists" / dataset_name).exists():
        logger.info(f"Saving ranked gene list to {file_dir / 'gene_lists' / dataset_name}")
        with open(file_dir / "gene_lists" / dataset_name, "w") as f:
            for gene in ranked_ensg_names:
                f.write(f"{gene}\n")

    return ranked_ensg_names
