"""
Integration tests for end-to-end workflows.
"""
import pytest
import pandas as pd
import numpy as np

from src.data.preprocessor import DataPreprocessor
from src.models.collaborative_filtering import ItemKNN
from src.evaluation.evaluator import RecommenderEvaluator


class TestEndToEndWorkflow:
    """Test end-to-end recommendation workflow."""

    @pytest.fixture
    def prepared_data(self, sample_ratings_df):
        """Prepare data for testing."""
        # Preprocess data
        preprocessor = DataPreprocessor(min_ratings_per_user=2, min_ratings_per_item=2)
        filtered_df = preprocessor.filter_data(sample_ratings_df.copy())
        encoded_df = preprocessor.encode_ids(filtered_df)

        # Split data
        train_df, val_df, test_df = preprocessor.temporal_split(
            encoded_df, test_size=0.2, val_size=0.1
        )

        return {
            'preprocessor': preprocessor,
            'train_df': train_df,
            'val_df': val_df,
            'test_df': test_df,
            'encoded_df': encoded_df
        }

    def test_full_training_evaluation_pipeline(self, prepared_data):
        """Test complete training and evaluation pipeline."""
        preprocessor = prepared_data['preprocessor']
        train_df = prepared_data['train_df']
        test_df = prepared_data['test_df']

        # Create interaction matrix
        interaction_matrix = preprocessor.create_interaction_matrix(train_df, implicit=True)

        # Train model
        model = ItemKNN(k=3, similarity='cosine')
        model.fit(interaction_matrix)

        # Verify model is trained
        assert model.similarity_matrix is not None

        # Generate recommendations
        recommendations = model.recommend(user_idx=0, n=5)
        assert len(recommendations) > 0

        # Evaluate model
        evaluator = RecommenderEvaluator(k_values=[3, 5])
        results = evaluator.evaluate_model(
            model,
            test_df,
            rating_threshold=3.0,
            n_items=interaction_matrix.shape[1]
        )

        # Check that evaluation metrics are computed
        assert 'ndcg@3' in results
        assert 'precision@3' in results
        assert 'recall@3' in results
        assert all(0 <= v <= 1 for k, v in results.items() if '@' in k)

    def test_data_preprocessing_pipeline(self, sample_ratings_df):
        """Test data preprocessing pipeline."""
        preprocessor = DataPreprocessor(min_ratings_per_user=2, min_ratings_per_item=2)

        # Filter data
        filtered_df = preprocessor.filter_data(sample_ratings_df.copy())
        assert len(filtered_df) > 0

        # Encode IDs
        encoded_df = preprocessor.encode_ids(filtered_df)
        assert 'user_idx' in encoded_df.columns
        assert 'item_idx' in encoded_df.columns

        # Create interaction matrix
        interaction_matrix = preprocessor.create_interaction_matrix(encoded_df, implicit=True)
        assert interaction_matrix.shape[0] > 0
        assert interaction_matrix.shape[1] > 0

        # Get stats
        stats = preprocessor.get_stats(encoded_df)
        assert stats['n_ratings'] == len(encoded_df)

    def test_model_comparison_workflow(self, prepared_data):
        """Test comparing multiple models."""
        preprocessor = prepared_data['preprocessor']
        train_df = prepared_data['train_df']
        test_df = prepared_data['test_df']

        # Create interaction matrix
        interaction_matrix = preprocessor.create_interaction_matrix(train_df, implicit=True)

        # Train multiple models
        models = {
            'ItemKNN_k3': ItemKNN(k=3, similarity='cosine'),
            'ItemKNN_k5': ItemKNN(k=5, similarity='cosine')
        }

        for model in models.values():
            model.fit(interaction_matrix)

        # Compare models
        evaluator = RecommenderEvaluator(k_values=[3, 5])
        comparison = evaluator.compare_models(
            models,
            test_df,
            rating_threshold=3.0,
            n_items=interaction_matrix.shape[1]
        )

        # Check comparison results
        assert isinstance(comparison, pd.DataFrame)
        assert len(comparison) == len(models)
        assert 'ndcg@3' in comparison.columns

    def test_recommendation_quality(self, prepared_data):
        """Test that recommendations make sense."""
        preprocessor = prepared_data['preprocessor']
        train_df = prepared_data['train_df']

        # Create interaction matrix
        interaction_matrix = preprocessor.create_interaction_matrix(train_df, implicit=True)

        # Train model
        model = ItemKNN(k=3, similarity='cosine')
        model.fit(interaction_matrix)

        # Get recommendations for a user
        user_idx = 0
        recommendations = model.recommend(user_idx, n=5)

        # Check that scores are in descending order
        scores = [score for _, score in recommendations]
        assert scores == sorted(scores, reverse=True)

        # Check that recommended items are valid
        n_items = interaction_matrix.shape[1]
        for item_idx, _ in recommendations:
            assert 0 <= item_idx < n_items

        # Check that we don't recommend items the user has already interacted with
        user_items = set(train_df[train_df['user_idx'] == user_idx]['item_idx'].values)
        recommended_items = {item_idx for item_idx, _ in recommendations}

        # At least some recommendations should be new items
        new_items = recommended_items - user_items
        assert len(new_items) > 0
