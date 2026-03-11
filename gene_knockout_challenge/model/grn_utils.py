"""Learn GRN skeleton and weights, following SCENIC/GEARS methods."""

from pathlib import Path

import anndata
import numpy as np
import pandas as pd
from helical.models.geneformer import Geneformer
from joblib import Parallel, delayed
from loguru import logger
from scipy import sparse
from sklearn.linear_model import LinearRegression
from tqdm import tqdm

from gene_knockout_challenge.results_analysis.utils import create_avg_raw_adata

from .grn_baseline import GRNBaselineModel


def load_and_preprocess_network(network_name: str) -> pd.DataFrame:
    """Load and preprocess GRNBoost2 network.

    The GRN was inferred using GRNBoost2 (arboreto), using the venv and script inside the grn_computation folder.
    Both for SALS and PN, the union of the 2000 best ranked genes with the ALS disease-specific genes were used
    to compute the networks.

    Parameters
    ----------
    network_name: str
    The name of the network to load.

    Returns
    -------
    network: pd.DataFrame
        The preprocessed network.

    Raises
    ------
    FileNotFoundError
        If the network's skeleton csv file is not found.
    """
    network_path = Path().cwd().parent / "gene_knockout_challenge/data/network_data" / f"{network_name}.csv"
    if not network_path.exists():
        raise FileNotFoundError(f"The network path could not be found: {network_path}")

    network = pd.read_csv(network_path)
    network = network.sort_values(by="importance", ascending=False)  # retain top 50 edges per target gene
    network = network.groupby("target").head(50)
    network = network.rename(columns={"TF": "source"})

    return network


def _fit_single_target(target: str, network: pd.DataFrame, adata_X: sparse._csr.csr_matrix, gene_to_idx: dict) -> list:
    """Worker function to process a single target gene.

    Parameters
    ----------
    target: str
        The target gene to fit the regression on.
    network: pd.DataFrame
        The skeleton of the network dataframe.
    adata_X: sparse._csr.csr_matrix
        The sparse raw count matrix.
    gene_to_idx: dict
        Mapping of genes to adata var idx.

    Returns
    -------
    results: list
        List of (parent, target, beta) for all parents of the target.
    """
    # Get parents for this target
    parents = network[network["target"] == target]["source"].values
    target_idx = gene_to_idx[target]
    parent_indices = [gene_to_idx[p] for p in parents]

    # Extract data
    X = adata_X[:, parent_indices].toarray()
    y = adata_X[:, target_idx].toarray()

    # Fit the linear model
    model = LinearRegression(fit_intercept=False)
    model.fit(X, y)

    # Return list of results for this target
    betas = model.coef_.flatten()
    results = [(p, target, b) for p, b in zip(parents, betas)]
    return results


def learn_network_weights(adata: anndata.AnnData, network: pd.DataFrame, dataset_name: str = "", n_jobs: int = -1):
    """
    Learn network weights for each potentiel target.

    Parameters
    ----------
    adata: anndata.AnnData
        The anndata containing the normalized counts.
    network: pd.DataFrame
        The skeleton of the network dataframe.
    dataset_name: str
        The name of the dataset from which to rank genes.
    n_jobs: int
        Number of jobs to run in parallel.

    Returns
    -------
    results: pd.DataFrame
        The network weights.

    Raises
    ------
    ValueError
        In case the log-CPM normalization is missing in the anndata layer.
    """
    file_dir = Path(__file__).resolve().parents[1]
    dataset_name = f"{dataset_name}.csv"
    # In case the weights were already computed
    if dataset_name != "" and (file_dir / "data" / "network_data" / dataset_name).exists():
        logger.info(
            f"Loading already pre-computed ranked gene list:\n{file_dir / 'data' / 'network_data' / dataset_name}"
        )
        results = pd.read_csv(file_dir / "data" / "network_data" / dataset_name, index_col=0)
        return results

    if "log_cpm" not in adata.layers:
        raise ValueError("The log-CPM normalization is missing in the anndata layer.")

    adata_norm = adata.layers["log_cpm"]  # avoid serializing the whole anndata
    targets = network["target"].unique()
    var_names = adata.var_names.tolist()
    gene_to_idx = {gene: i for i, gene in enumerate(var_names)}

    logger.info(f"Fitting linear models for {len(targets)} targets using {n_jobs} cores...")
    results = Parallel(n_jobs=n_jobs)(
        delayed(_fit_single_target)(target, network, adata_norm, gene_to_idx)
        for target in tqdm(targets, desc="Weight Learning")
    )

    # Format the result
    results = [item for sublist in results for item in sublist]
    results = pd.DataFrame(results, columns=["source", "target", "importance"])

    # Save weights
    if dataset_name != "" and not (file_dir / "data" / "network_data" / dataset_name).exists():
        logger.info(f"Saving network weights to {file_dir / 'data' / 'network_data' / dataset_name}")
        results.to_csv(file_dir / "data" / "network_data" / dataset_name)

    return results


def simulate_sals_perturb(
    average_test_sals: np.array,
    adata_genes: list,
    max_test_sals: float,
    grn_model,  #: GRNBaselineModel,
    perturbation_filename: str = "sals_perturbation",
) -> tuple[dict, np.array, np.array]:
    """
    Simulates a therapeutic rescue of SALS cells with perturbation.

    Parameters:
    -----------
    average_test_sals: np.array
        The baseline mean expression vector of the SALS cells.
    adata_genes: list
        The genes of the adata used to compute the average expression.
    max_test_sals: float
        The global maximum expression value found in the test dataset.
    grn_model: GRNBaselineModel
        The baseline GRN model (must have a .simulate_knock() method).
    perturbation_filename: str
        Path to the CSV containing 'gene_symbol' and 'perturbation' columns.

    Returns:
    --------
    genes_magnitude: dict
        The gene magnitude used to compute the results.
    final_state: np.array
        The predicted expression state after network-wide ripple effects.
    delta: np.array
        The raw change in expression predicted by the GRN.

    Raise
    -----
    FileNotFoundError
        If the perturbation CSV path is not found.
    """
    perturbation_path = Path().cwd().parent / "gene_knockout_challenge/data/gene_lists" / f"{perturbation_filename}.csv"
    if not perturbation_path.exists():
        raise FileNotFoundError(f"The perturbation_path path could not be found: {perturbation_path}")
    pert_df = pd.read_csv(perturbation_path)

    genes_magnitude = {}
    up_threshold = 0.5 * max_test_sals  # 50% threshold when knocking-up
    for _, row in pert_df.iterrows():
        gene = row["gene_symbol"]
        action = row["perturbation"]
        if gene in adata_genes:
            current_val = float(average_test_sals[adata_genes.index(gene)])
            if action == "in":
                # Full Knock-in: Target is the global max
                genes_magnitude[gene] = max_test_sals - current_val
            elif action == "up":
                # Moderate Knock-up: Target is 50% of global max
                genes_magnitude[gene] = up_threshold - current_val
            elif action == "down":
                # Moderate Knock-down: 50% reduction of current
                genes_magnitude[gene] = -0.5 * current_val
            elif action == "out":
                # Full Knock-out: Target is 0
                genes_magnitude[gene] = -current_val

    # Apply the perturbations to the GRN to get ripple effects
    delta = grn_model.simulate_knock(genes_magnitude)
    final_state = (average_test_sals + delta).clip(min=0, max=max_test_sals)  # clip to biological boundaries

    return genes_magnitude, final_state, delta


def simulate_sals_perturb_univiariate(
    weights_train_SALS: pd.DataFrame,
    geneformer_model: Geneformer,
    union_genes_SALS: list,
    average_test_sals: np.array,
    reference_adata: anndata.AnnData,
    max_test_sals: float,
    perturbation_filename: str = "sals_perturbation",
) -> anndata.AnnData:
    """
    Simulates a unviariate therapeutic rescue of SALS cells with perturbation, and embed with GeneFormer.

    Parameters:
    -----------
    weights_train_SALS: pd.DataFrame
        The learned weights of the GRN baseline.
    geneformer_model: GeneFormer
        The GeneFormer model to use.
    union_genes_SALS: list
        All the genes used for the GRN.
    average_test_sals: np.array
        The baseline mean expression vector of the SALS cells.
    reference_adata: anndata.AnnData
        The reference anndata.
    max_test_sals: float
        The global maximum expression value found in the test dataset.
    perturbation_filename: str
        Path to the CSV containing 'gene_symbol' and 'perturbation' columns.

    Returns:
    --------
    adata_test_perturbed_sals_embed: anndata.AnnData
        The embedded perturbed data, one row for each perturbation.

    Raise
    -----
    FileNotFoundError
        If the perturbation CSV path is not found.
    """
    perturbation_path = Path().cwd().parent / "gene_knockout_challenge/data/gene_lists" / f"{perturbation_filename}.csv"
    if not perturbation_path.exists():
        raise FileNotFoundError(f"The perturbation_path path could not be found: {perturbation_path}")
    pert_df = pd.read_csv(perturbation_path)

    up_threshold = 0.5 * max_test_sals  # 50% threshold when knocking-up
    adata_perturbed_sals_all = []
    for _, row in tqdm(pert_df.iterrows()):
        # Initialize the GRN baseline
        grn_model = GRNBaselineModel(grn_weights=weights_train_SALS, gene_list=union_genes_SALS, hops=3)

        # Choose a perturbation magnitude
        gene = row["gene_symbol"]
        action = row["perturbation"]
        genes_magnitude = {}
        if gene in (adata_genes := list(reference_adata.var_names)):
            current_val = float(average_test_sals[adata_genes.index(gene)])
            if action == "in":
                genes_magnitude[gene] = max_test_sals - current_val
            elif action == "up":
                genes_magnitude[gene] = up_threshold - current_val
            elif action == "down":
                genes_magnitude[gene] = -0.5 * current_val
            elif action == "out":
                genes_magnitude[gene] = -current_val

        # Apply the perturbations to the GRN to get ripple effects
        delta = grn_model.simulate_knock(genes_magnitude)
        final_state = (average_test_sals + delta).clip(min=0, max=max_test_sals)  # clip to biological boundaries

        # Create the individual adata
        adata_perturbed_sals = create_avg_raw_adata(
            final_state,
            reference_adata,
            union_genes_SALS,
        )
        adata_perturbed_sals.obs["perturbed_gene"] = gene
        adata_perturbed_sals_all.append(adata_perturbed_sals)

    adata_perturbed_sals_all = anndata.concat(adata_perturbed_sals_all, merge="same")

    # Embed the adata
    geneformer_test_perturbed_sals = geneformer_model.process_data(adata_perturbed_sals_all, gene_names="ensembl_id")
    embeddings_test_perturbed_sals = geneformer_model.get_embeddings(geneformer_test_perturbed_sals)

    # Create embedded adata
    var_names = [f"latent_dim_{i}" for i in range(embeddings_test_perturbed_sals.shape[1])]
    adata_test_perturbed_sals_embed = anndata.AnnData(
        X=embeddings_test_perturbed_sals.astype(np.float32),
        var=pd.DataFrame(index=var_names),
        obs=adata_perturbed_sals_all.obs.copy(),
    )
    adata_test_perturbed_sals_embed.obs["condition"] = "Perturbed"

    return adata_test_perturbed_sals_embed
