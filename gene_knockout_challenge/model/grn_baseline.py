"""Use the GRN baseline to propagate knock-downs and knock-ups."""

import networkx as nx
import numpy as np
import pandas as pd


class GRNBaselineModel:
    """
    Propagate knock-ups and knock-downs with the GRN baseline.
    """

    def __init__(self, grn_weights: pd.DataFrame, gene_list: list, hops: int = 3):
        """
        Initialize the adjancency and propagation matrices.

        Parmeters
        ---------
        grn_weights: pd.DataFrame
            The network weights.
        gene_list: list
            List of HGNC IDs corresponding to the model's input order.
        hops: int
            The number of propagation steps to take along the graph.
        """
        self.gene_list = gene_list
        self.hops = hops

        # Create Directed Graph
        self.G = nx.from_pandas_edgelist(
            grn_weights, source="source", target="target", edge_attr="importance", create_using=nx.DiGraph()
        )

        # Ensure all genes are nodes in the graph
        missing_nodes = [g for g in self.gene_list if g not in self.G.nodes()]
        self.G.add_nodes_from(missing_nodes)

        # Build base adjacency matrix
        W = nx.to_numpy_array(self.G, nodelist=self.gene_list, weight="importance")
        A_base = W.T
        np.fill_diagonal(A_base, 0)

        # Pre-compute the propagation matrix
        self.A_prop = self._compute_propagation_matrix(A_base)

    def _compute_propagation_matrix(self, A_base: np.array) -> np.array:
        """
        Sum the effects of 1-hop, 2-hop... h-hop neighbors

        Parameters
        ----------
        A_base: np.array
            The base adjacency matrix.

        Returns
        -------
        A_accum: np.array
            The propagation matrix.
        """
        A_accum = A_base.copy()
        A_current = A_base.copy()

        for _ in range(self.hops - 1):
            A_current = A_current @ A_base
            A_accum += A_current

        return A_accum

    def simulate_knock(self, knock_magnitude: dict):
        """
        Simulate a knock-down or a knock-up.

        Parameters
        ----------
        knock_magnitude: dict
            Mapping the ENSG IDs to knock to their magnitude:
            positive for a knock up, negative for a knock down).

        Returns
        -------
        total_shift: np.array
            The average shift in gene expression through the network.

        Raise
        -----
        ValueError
            If some genes provided to knock-up/down are not in the gene_list attribute.
        """
        # Zero everywhere except the perturbed genes
        theta = np.zeros(len(self.gene_list))
        if len(non_valid_genes := set(knock_magnitude.keys()) - set(self.gene_list)) > 0:
            raise ValueError(
                "Some genes provided to knock up/down are not in the original gene_list attribute: "
                f"{non_valid_genes}.\nRemove them from the dictionary."
            )
        else:
            for gene, magnitude in knock_magnitude.items():
                idx = self.gene_list.index(gene)
                theta[idx] = magnitude

        # Propagate the signal
        delta = self.A_prop @ theta  # (A^1 + ... + A^k) * theta
        total_shift = delta + theta  # propagated effects + initial perturbation

        return total_shift
