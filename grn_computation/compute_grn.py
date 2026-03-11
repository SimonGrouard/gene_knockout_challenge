"""Compute the GRN using grnboost2 (arboreto)."""

import pandas as pd
from arboreto.algo import grnboost2
from distributed import Client, LocalCluster


GLOBAL_DIR = "/Users/simongrouard/Desktop/code"
FILENAME = "x_train_pn"


def run_computation():
    X_train_PN = pd.read_parquet(f"{GLOBAL_DIR}/{FILENAME}.parquet")  # 2000 best ranked genes + als-related genes
    X_train_PN = X_train_PN.sample(n=5000, random_state=42)  # down-sample to 5000 cells
    genes = X_train_PN.columns.tolist()

    print("Starting Dask Cluster...")

    with LocalCluster(n_workers=8, threads_per_worker=1, memory_limit="2.5GB") as cluster:
        with Client(cluster) as client:
            print(f"Dashboard available at: {client.dashboard_link}")

            network = grnboost2(expression_data=X_train_PN, tf_names=genes, client_or_address=client, verbose=True)

            network.to_csv(
                f"{GLOBAL_DIR}/gene_knockout_challenge/gene_knockout_challenge/data/network_data/{FILENAME}_network.csv",
                index=False,
            )
            print("Computation complete. Results saved.")


if __name__ == "__main__":
    run_computation()
