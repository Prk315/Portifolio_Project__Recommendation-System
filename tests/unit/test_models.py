"""
Unit tests for recommendation models.
"""
import pytest
import numpy as np
from scipy.sparse import csr_matrix

from src.models.collaborative_filtering import UserKNN, ItemKNN


class TestItemKNN:
    """Test suite for Item-based KNN."""

    def test_init(self):
        """Test ItemKNN initialization."""
        model = ItemKNN(k=20, similarity='cosine')
        assert model.k == 20
        assert model.similarity == 'cosine'
        assert model.similarity_matrix is None

    def test_fit(self, sample_interaction_matrix):
        """Test ItemKNN fit method."""
        model = ItemKNN(k=3, similarity='cosine')
        model.fit(sample_interaction_matrix)

        # Check that similarity matrix is created
        assert model.similarity_matrix is not None
        assert model.similarity_matrix.shape[0] == sample_interaction_matrix.shape[1]
        assert model.similarity_matrix.shape[1] == sample_interaction_matrix.shape[1]

    def test_recommend_returns_items(self, sample_interaction_matrix):
        """Test that recommend returns item recommendations."""
        model = ItemKNN(k=3, similarity='cosine')
        model.fit(sample_interaction_matrix)

        user_idx = 0
        recommendations = model.recommend(user_idx, n=5)

        # Check that recommendations is a list
        assert isinstance(recommendations, list)

        # Check that we get recommendations
        assert len(recommendations) > 0

        # Check that each recommendation is a tuple of (item_idx, score)
        for item_idx, score in recommendations:
            assert isinstance(item_idx, (int, np.integer))
            assert isinstance(score, (float, np.floating))
            assert score >= 0

    def test_get_similar_items(self, sample_interaction_matrix):
        """Test get_similar_items method."""
        model = ItemKNN(k=3, similarity='cosine')
        model.fit(sample_interaction_matrix)

        item_idx = 0
        similar_items = model.get_similar_items(item_idx, n=3)

        # Check structure
        assert isinstance(similar_items, list)
        assert len(similar_items) <= 3

        # Check that each item is a tuple
        for similar_item_idx, score in similar_items:
            assert isinstance(similar_item_idx, (int, np.integer))
            assert isinstance(score, (float, np.floating))

    def test_different_similarity_metrics(self, sample_interaction_matrix):
        """Test different similarity metrics."""
        for similarity in ['cosine', 'jaccard']:
            model = ItemKNN(k=3, similarity=similarity)
            model.fit(sample_interaction_matrix)

            # Should be able to generate recommendations
            recommendations = model.recommend(user_idx=0, n=3)
            assert len(recommendations) > 0


class TestUserKNN:
    """Test suite for User-based KNN."""

    def test_init(self):
        """Test UserKNN initialization."""
        model = UserKNN(k=20, similarity='cosine')
        assert model.k == 20
        assert model.similarity == 'cosine'
        assert model.similarity_matrix is None

    def test_fit(self, sample_interaction_matrix):
        """Test UserKNN fit method."""
        model = UserKNN(k=3, similarity='cosine')
        model.fit(sample_interaction_matrix)

        # Check that similarity matrix is created
        assert model.similarity_matrix is not None
        assert model.similarity_matrix.shape[0] == sample_interaction_matrix.shape[0]
        assert model.similarity_matrix.shape[1] == sample_interaction_matrix.shape[0]

    def test_recommend_returns_items(self, sample_interaction_matrix):
        """Test that recommend returns item recommendations."""
        model = UserKNN(k=3, similarity='cosine')
        model.fit(sample_interaction_matrix)

        user_idx = 0
        recommendations = model.recommend(user_idx, n=5)

        # Check that recommendations is a list
        assert isinstance(recommendations, list)

        # Check that we get recommendations
        assert len(recommendations) > 0

        # Check that each recommendation is a tuple of (item_idx, score)
        for item_idx, score in recommendations:
            assert isinstance(item_idx, (int, np.integer))
            assert isinstance(score, (float, np.floating))

    def test_recommend_different_users(self, sample_interaction_matrix):
        """Test recommendations for different users."""
        model = UserKNN(k=3, similarity='cosine')
        model.fit(sample_interaction_matrix)

        # Get recommendations for two different users
        recs_user_0 = model.recommend(user_idx=0, n=3)
        recs_user_1 = model.recommend(user_idx=1, n=3)

        # Recommendations should exist for both users
        assert len(recs_user_0) > 0
        assert len(recs_user_1) > 0
