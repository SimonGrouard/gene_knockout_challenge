"""Results analysis utils."""

from pathlib import Path

import anndata
import numpy as np
import pandas as pd
import scanpy as sc
from loguru import logger
from scipy.spatial.distance import cosine
from sklearn.neighbors import NearestNeighbors


def create_avg_raw_adata(
    counts_array: np.array,
    reference_adata: anndata.AnnData,
    reference_genes: list,
    target_sum: int = 1e4,
):
    """
    Creates a 1-cell AnnData object with raw integer counts.

    Parameters
    ----------
    counts_vector: np.array
        The log-CPM counts array to transform.
    reference_adata: anndata.AnnData
        The original anndata.
    reference_genes: list
        The genes used in the network.
    target_sum: int
        The scaling sum by which CPM was created.

    Returns
    -------
    new_adata: anndata.AnnData
        The new anndata.
    """
    data_row = counts_array.reshape(1, -1)
    normalized_counts = np.expm1(data_row)  # reverse log1p

    avg_library_size = reference_adata.obs["n_counts"].mean()  # average library size
    raw_counts = (normalized_counts * avg_library_size) / target_sum  # reverse cpm normalization

    # Create anndata
    new_adata = anndata.AnnData(
        X=np.round(raw_counts).astype(np.int32),
        var=reference_adata.var.loc[reference_genes],
        obs=pd.DataFrame(index=["average_cell"], data={"n_counts": [avg_library_size]}),
    )
    return new_adata


def load_precomputed_embeddings(embedding_name: str = "") -> np.array:
    """
    Load precomputed embeddings from GeneFormer.

    Parameters
    ----------
    embedding_name: str
        The name of the embedding to load.

    Results
    -------
    embeddings: np.array
        The loaded embeddings.

    Raises
    ------
    FileNotFoundError
        If the embedding is not found.
    """
    file_dir = Path(__file__).resolve().parents[1]
    dataset_name = f"{embedding_name}.npy"
    if dataset_name != "" and (file_dir / "data/embedded_data" / dataset_name).exists():
        logger.info(f"Loading already pre-computed ranked gene list:\n{file_dir / 'data/embedded_data' / dataset_name}")
        embeddings = np.load(file_dir / "data/embedded_data" / dataset_name)
        return embeddings
    else:
        raise FileNotFoundError(f"Embedding was not found: {file_dir / 'data/embedded_data' / dataset_name}")


def load_embedded_adata(split: str, condition: list[str]) -> anndata.AnnData:
    """
    Load the embedded anndatas for train or test splits.

    Parameters
    ----------
    split: str
        The name of the split, either train or test.
    condition: list[str]
        A list containing the conditions to load (`sals`, `pn` or both).
        If both, the two anndatas are combined.

    Results
    -------
    adata_combined: anndata.AnnData
        The combined (PN and SALS) anndata of the split.

    Raises
    ------
    FileNotFoundError
        If the split name is not train or test.
    """
    file_dir = Path(__file__).resolve().parents[1]
    adata_combined = []
    for cond in condition:
        dataset_name = f"{split}_{cond}.h5ad"
        if not (file_dir / "data/embedded_data" / dataset_name).exists():
            raise FileNotFoundError(f"Embedded anndata was not found: {file_dir / 'data/embedded_data' / dataset_name}")
        adata_embed = sc.read_h5ad(file_dir / "data/embedded_data" / dataset_name)
        adata_embed.obs["condition"] = cond
        adata_combined.append(adata_embed)

    adata_combined = anndata.concat(adata_combined, join="inner")

    return adata_combined


def compute_rescue_ratio(adata_combined: anndata.AnnData) -> tuple[float, float, float]:
    """ "
    Compute the cosine similarities and rescue ratio from perturbing the data.

    Parameters
    ----------
    adata_combined: anndata.AnnData
        The anndata containing the PN, SALS and perturbed embedded data.

    Returns
    -------
    rescue_ratio: float
        The ratio of distances, interpreted as:
        - 0 = Still SALS-like
        - 1 = Perfectly Healthy-like
        - >1 = Over-corrected
    dist_sals_to_pn: float
        The cosine similarity between SALS and PN centroids.
    dist_pert_to_pn: float
        The cosine similarity between the PN centroid and the perturbed data.
    """
    emb_pn = adata_combined[adata_combined.obs["condition"] == "PN"].X
    emb_sals = adata_combined[adata_combined.obs["condition"] == "SALS"].X
    emb_pert = adata_combined[adata_combined.obs["condition"] == "Perturbed"].X[0]  # single row

    # Calculate Centroids
    centroid_pn = np.mean(emb_pn, axis=0)
    centroid_sals = np.mean(emb_sals, axis=0)

    # Calculate cosine similarities and rescue ratio
    dist_sals_to_pn = cosine(centroid_sals, centroid_pn)
    dist_pert_to_pn = cosine(emb_pert, centroid_pn)
    dist_pert_to_sals = cosine(emb_pert, centroid_sals)
    rescue_ratio = (dist_pert_to_sals) / (dist_pert_to_sals + dist_pert_to_pn)

    return rescue_ratio, dist_sals_to_pn, dist_pert_to_pn


def neighborhood_analysis(adata_combined: anndata.AnnData, n_neighbors: int = 50) -> int:
    """
    Neighborhood analysis of the perturbed cell.

    Parameters
    ----------
    adata_combined: anndata.AnnData
        The anndata containing the PN, SALS and perturbed embedded data.
    n_neighbors: int
        The number of neighbors to use.

    Returns
    -------
    pn_counts: int
        The number of healthy neighbors.
    """
    # PN and SALS cells
    ref_mask = adata_combined.obs["condition"].isin(["PN", "SALS"])
    ref_embeddings = adata_combined[ref_mask].X
    ref_labels = adata_combined[ref_mask].obs["condition"].values

    # Perturbed cell
    query_emb = adata_combined[adata_combined.obs["condition"] == "Perturbed"].X

    # Fit NN and find neighbors
    nn = NearestNeighbors(n_neighbors=n_neighbors, metric="cosine")
    nn.fit(ref_embeddings)
    _, indices = nn.kneighbors(query_emb)

    # Count the labels of the neighbors
    neighbor_labels = ref_labels[indices][0]
    pn_count = np.sum(neighbor_labels == "PN")

    return pn_count
