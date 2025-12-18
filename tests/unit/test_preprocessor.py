"""
Unit tests for DataPreprocessor class.
"""
import pytest
import pandas as pd
import numpy as np
from scipy.sparse import csr_matrix

from src.data.preprocessor import DataPreprocessor


class TestDataPreprocessor:
    """Test suite for DataPreprocessor."""

    def test_init(self):
        """Test preprocessor initialization."""
        preprocessor = DataPreprocessor(min_ratings_per_user=5, min_ratings_per_item=3)
        assert preprocessor.min_ratings_per_user == 5
        assert preprocessor.min_ratings_per_item == 3
        assert preprocessor.user_encoder == {}
        assert preprocessor.item_encoder == {}

    def test_filter_data(self, sample_ratings_df):
        """Test data filtering."""
        preprocessor = DataPreprocessor(min_ratings_per_user=2, min_ratings_per_item=2)
        filtered_df = preprocessor.filter_data(sample_ratings_df)

        # Check that all users have at least min_ratings_per_user ratings
        user_counts = filtered_df['userId'].value_counts()
        assert all(user_counts >= 2)

        # Check that all items have at least min_ratings_per_item ratings
        item_counts = filtered_df['itemId'].value_counts()
        assert all(item_counts >= 2)

    def test_encode_ids(self, sample_ratings_df):
        """Test user and item ID encoding."""
        preprocessor = DataPreprocessor()
        encoded_df = preprocessor.encode_ids(sample_ratings_df)

        # Check that encoded columns exist
        assert 'user_idx' in encoded_df.columns
        assert 'item_idx' in encoded_df.columns

        # Check that indices start from 0
        assert encoded_df['user_idx'].min() == 0
        assert encoded_df['item_idx'].min() == 0

        # Check that indices are consecutive
        assert encoded_df['user_idx'].max() == sample_ratings_df['userId'].nunique() - 1
        assert encoded_df['item_idx'].max() == sample_ratings_df['movieId'].nunique() - 1

        # Check encoder/decoder consistency
        for user_id, user_idx in preprocessor.user_encoder.items():
            assert preprocessor.user_decoder[user_idx] == user_id

        for item_id, item_idx in preprocessor.item_encoder.items():
            assert preprocessor.item_decoder[item_idx] == item_id

    def test_create_interaction_matrix_explicit(self, sample_encoded_df):
        """Test interaction matrix creation with explicit ratings."""
        preprocessor = DataPreprocessor()
        matrix = preprocessor.create_interaction_matrix(sample_encoded_df, implicit=False)

        # Check matrix shape
        n_users = sample_encoded_df['user_idx'].max() + 1
        n_items = sample_encoded_df['item_idx'].max() + 1
        assert matrix.shape == (n_users, n_items)

        # Check matrix type
        assert isinstance(matrix, csr_matrix)

        # Check that values match ratings
        for _, row in sample_encoded_df.iterrows():
            user_idx = row['user_idx']
            item_idx = row['item_idx']
            rating = row['rating']
            assert matrix[user_idx, item_idx] == rating

    def test_create_interaction_matrix_implicit(self, sample_encoded_df):
        """Test interaction matrix creation with implicit feedback."""
        preprocessor = DataPreprocessor()
        matrix = preprocessor.create_interaction_matrix(sample_encoded_df, implicit=True)

        # Check that all non-zero values are 1
        assert all(matrix.data == 1.0)

        # Check number of interactions
        assert matrix.nnz == len(sample_encoded_df)

    def test_temporal_split(self, sample_ratings_df):
        """Test temporal train/test split."""
        preprocessor = DataPreprocessor()
        train_df, val_df, test_df = preprocessor.temporal_split(
            sample_ratings_df, test_size=0.2, val_size=0.1
        )

        # Check sizes
        total_size = len(sample_ratings_df)
        assert len(train_df) == int(total_size * 0.7)
        assert len(val_df) == int(total_size * 0.1)
        assert len(test_df) >= int(total_size * 0.2)

        # Check temporal ordering
        assert train_df['timestamp'].max() <= val_df['timestamp'].min()
        assert val_df['timestamp'].max() <= test_df['timestamp'].min()

    def test_user_based_split(self, sample_ratings_df):
        """Test user-based train/test split."""
        preprocessor = DataPreprocessor()
        train_df, test_df = preprocessor.user_based_split(
            sample_ratings_df, test_size=0.2, random_state=42
        )

        # Check that all users appear in both sets (or at least in train)
        train_users = set(train_df['userId'].unique())
        test_users = set(test_df['userId'].unique())
        all_users = set(sample_ratings_df['userId'].unique())

        assert train_users == all_users or train_users.union(test_users) == all_users

    def test_get_stats(self, sample_ratings_df):
        """Test dataset statistics computation."""
        preprocessor = DataPreprocessor()
        stats = preprocessor.get_stats(sample_ratings_df)

        # Check that all expected keys are present
        expected_keys = ['n_ratings', 'n_users', 'n_items', 'sparsity',
                        'avg_ratings_per_user', 'avg_ratings_per_item',
                        'rating_mean', 'rating_std']
        assert all(key in stats for key in expected_keys)

        # Check values
        assert stats['n_ratings'] == len(sample_ratings_df)
        assert stats['n_users'] == sample_ratings_df['userId'].nunique()
        assert stats['n_items'] == sample_ratings_df['movieId'].nunique()
        assert 0 <= stats['sparsity'] <= 1
        assert stats['rating_mean'] == sample_ratings_df['rating'].mean()

    def test_filter_data_with_column_rename(self, sample_ratings_df):
        """Test that filter_data handles movieId to itemId renaming."""
        preprocessor = DataPreprocessor(min_ratings_per_user=2, min_ratings_per_item=2)
        filtered_df = preprocessor.filter_data(sample_ratings_df)

        # Should have itemId column after filtering
        assert 'itemId' in filtered_df.columns
        assert 'movieId' not in filtered_df.columns
