"""
Pytest configuration and shared fixtures.
"""
import pytest
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix


@pytest.fixture
def sample_ratings_df():
    """Create a sample ratings DataFrame for testing."""
    data = {
        'userId': [1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4, 5, 5, 5],
        'movieId': [1, 2, 3, 1, 2, 4, 1, 3, 4, 2, 3, 5, 1, 4, 5],
        'rating': [5.0, 4.0, 3.0, 4.0, 5.0, 3.0, 5.0, 4.0, 2.0, 3.0, 4.0, 5.0, 4.0, 3.0, 5.0],
        'timestamp': [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008, 1009, 1010, 1011, 1012, 1013, 1014]
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_movies_df():
    """Create a sample movies DataFrame for testing."""
    data = {
        'movieId': [1, 2, 3, 4, 5],
        'title': ['Movie 1', 'Movie 2', 'Movie 3', 'Movie 4', 'Movie 5'],
        'genres': ['Action', 'Comedy', 'Drama', 'Action|Comedy', 'Drama|Thriller']
    }
    return pd.DataFrame(data)


@pytest.fixture
def sample_interaction_matrix():
    """Create a sample sparse interaction matrix for testing."""
    # 5 users, 5 items
    row = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 3, 3, 3, 4, 4, 4])
    col = np.array([0, 1, 2, 0, 1, 3, 0, 2, 3, 1, 2, 4, 0, 3, 4])
    data = np.ones(15)
    return csr_matrix((data, (row, col)), shape=(5, 5))


@pytest.fixture
def sample_encoded_df():
    """Create a sample DataFrame with encoded user and item indices."""
    data = {
        'userId': [1, 1, 1, 2, 2, 2, 3, 3, 3],
        'movieId': [1, 2, 3, 1, 2, 4, 1, 3, 4],
        'user_idx': [0, 0, 0, 1, 1, 1, 2, 2, 2],
        'item_idx': [0, 1, 2, 0, 1, 3, 0, 2, 3],
        'rating': [5.0, 4.0, 3.0, 4.0, 5.0, 3.0, 5.0, 4.0, 2.0],
        'timestamp': [1000, 1001, 1002, 1003, 1004, 1005, 1006, 1007, 1008]
    }
    return pd.DataFrame(data)
