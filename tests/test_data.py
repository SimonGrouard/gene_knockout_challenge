"""Tests related to the data loading."""

import pytest
import pickle
import numpy as np
from pathlib import Path
from unittest.mock import patch, mock_open

from gene_knockout_challenge.data.data_analysis.utils import rank_genes

# Mock data for testing
MOCK_TOKEN_DICT = {"ENSG001": 10, "ENSG002": 20, "ENSG003": 30}
MOCK_DATASET = [
    {"input_ids": [10, 20, 30]}, # Index 0, 1, 2
    {"input_ids": [20, 10, 30]}  # Index 0, 1, 2
]

@patch("pickle.load")
def test_rank_genes_logic(mock_pickle):
    """Test core ranking math: ENSG003 should be last (highest average index)."""
    
    # We patch the class method directly
    with patch.object(Path, "exists") as mock_exists:
        # Robust side effect: Check the 'self' of the call if args is empty
        def side_effect(*args, **kwargs):
            # mock_exists.call_args gives us the most recent call
            # We check the string representation of the Path object that called .exists()
            called_path = str(mock_exists.call_args[0][0]) if mock_exists.call_args[0] else ""
            return called_path.endswith(".pkl")
        
        mock_exists.side_effect = side_effect
        mock_pickle.return_value = MOCK_TOKEN_DICT
        
        with patch("builtins.open", mock_open()):
            results = rank_genes(MOCK_DATASET, dataset_name="")
            
            assert "ENSG003" in results
            assert results[-1] == "ENSG003"

def test_rank_genes_precomputed():
    """Test if function returns pre-computed list if file exists."""
    
    with patch.object(Path, "exists") as mock_exists:
        mock_exists.side_effect = lambda *args: "precomputed.txt" in str(mock_exists.call_args[0][0])
        precomputed_data = "ENSG_PRE\nENSG_COMP"
        
        with patch("builtins.open", mock_open(read_data=precomputed_data)):
            results = rank_genes([], dataset_name="precomputed")
            assert results == ["ENSG_PRE", "ENSG_COMP"]

def test_rank_genes_file_not_found():
    """Test if FileNotFoundError is raised when token dict is missing."""
    
    with patch.object(Path, "exists", return_value=False):
        with pytest.raises(FileNotFoundError):
            rank_genes(MOCK_DATASET, dataset_name="")
            