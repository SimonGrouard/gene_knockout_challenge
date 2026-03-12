# Gene Knockout Analysis with Embeddings

## Overview

This project focuses on analysing **gene knockouts**.
The goal is to develop a workflow to simulate knock-up and knock-down experiments for specified genes and apply it to the amyotrophic lateral sclerosis (ALS) disease.

---

## Prerequisites

- `uv` package manager: follow [instructions](https://docs.astral.sh/uv/getting-started/installation/) to install it.

## Installation

After cloning the repository, on the repository directory, run:

```bash
uv sync
```

To activate your environment, run:

```bash
source .venv/bin/activate
```

## Download the data

The curated dataset is the property of Helical AI.

After downloading the curated dataset at the `insert/a/path/counts_combined_filtered_BA4_sALS_PN.h5ad` path, change the `ALS_CURATED_DIR` global constant defined in `~/gene_knockout_challenge/src/gene_knockout_challenge/data/data_analysis/utils.py`, by adding the same `/insert/a/path/`.

More information about the dataset can be found on the [NCBI website](https://www.ncbi.nlm.nih.gov/geo/query/acc.cgi?acc=GSE174332).

## Repository structure

```text
.
├── gene_knockout_challenge     # Main package source code to run the notebooks folder
│ ├── data/                     # Data loading, preprocessing, visualization
│ │     ├── data_analysis       # Everything related to loading, preprocessing, visualizing
│ │     ├── embedded_data       # Already-computed GeneFormerV2 embedded data
│ │     ├── gene_lists          # Gene lists used across the repository
│ │     ├── network_data        # Already-computed data after fitting the GRN baseline
│ ├── model/                    # Methods definition and training
│ ├── results_analysis/         # Results analysis and plotting
│ └── train/                    # Training orchestration logic
├── grn_computation/            # A submodule with specific library needs to compute the GRN baseline with GRNBoost2
├── notebooks/                  # Task 1, 2, 3 and 4
├── tests/                      # Unit and integration tests
├── pyproject.toml              # Project metadata and dependencies
├── uv.lock                     # Pin-point dependency lockfile (by uv)
└── README.md                   # Project documentation
```

## Usage

### Task

In the `notebooks` directory, read (or run) each of them present, named `task1.ipynb`, `task2.ipynb`, ...

### Contribution

If you wish to contribute to the repository, run the following to install pre-commit hooks:

```bash
pre-commit install
```

To run the hooks and pytest tests before committing, run:

```bash
pre-commit run --all-files
```

To run tests alone, run for instance:

```bash
python -m pytest tests/test_data.py
```
