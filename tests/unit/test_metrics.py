"""
Unit tests for ranking metrics.
"""
import pytest
import numpy as np
from src.evaluation.metrics import RankingMetrics, OnlineEvaluator


class TestRankingMetrics:
    """Test suite for RankingMetrics."""

    def test_precision_at_k(self):
        """Test Precision@K calculation."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5}

        # Precision@3: 2/3
        assert RankingMetrics.precision_at_k(recommended, relevant, k=3) == pytest.approx(2/3)

        # Precision@5: 3/5
        assert RankingMetrics.precision_at_k(recommended, relevant, k=5) == pytest.approx(3/5)

        # Empty recommended list
        assert RankingMetrics.precision_at_k([], relevant, k=5) == 0.0

        # k=0
        assert RankingMetrics.precision_at_k(recommended, relevant, k=0) == 0.0

    def test_recall_at_k(self):
        """Test Recall@K calculation."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5}

        # Recall@3: 2/3
        assert RankingMetrics.recall_at_k(recommended, relevant, k=3) == pytest.approx(2/3)

        # Recall@5: 3/3 = 1.0
        assert RankingMetrics.recall_at_k(recommended, relevant, k=5) == pytest.approx(1.0)

        # Empty relevant set
        assert RankingMetrics.recall_at_k(recommended, set(), k=5) == 0.0

    def test_f1_at_k(self):
        """Test F1@K calculation."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5}

        f1 = RankingMetrics.f1_at_k(recommended, relevant, k=5)
        precision = RankingMetrics.precision_at_k(recommended, relevant, k=5)
        recall = RankingMetrics.recall_at_k(recommended, relevant, k=5)

        expected_f1 = 2 * (precision * recall) / (precision + recall)
        assert f1 == pytest.approx(expected_f1)

        # When precision and recall are both 0
        assert RankingMetrics.f1_at_k([], set(), k=5) == 0.0

    def test_average_precision_at_k(self):
        """Test Average Precision@K calculation."""
        # Perfect ranking: all relevant items at top
        recommended = [1, 3, 5, 2, 4]
        relevant = {1, 3, 5}

        # AP@3 = (1/1 + 2/2 + 3/3) / 3 = 1.0
        assert RankingMetrics.average_precision_at_k(recommended, relevant, k=3) == pytest.approx(1.0)

        # Poor ranking: relevant items at bottom
        recommended = [2, 4, 6, 1, 3]
        relevant = {1, 3}

        # AP@5 = (1/4 + 2/5) / 2
        expected_ap = (1/4 + 2/5) / 2
        assert RankingMetrics.average_precision_at_k(recommended, relevant, k=5) == pytest.approx(expected_ap)

        # Empty relevant set
        assert RankingMetrics.average_precision_at_k(recommended, set(), k=5) == 0.0

    def test_mean_average_precision_at_k(self):
        """Test Mean Average Precision@K calculation."""
        all_recommended = [
            [1, 2, 3],
            [4, 5, 6],
            [1, 4, 7]
        ]
        all_relevant = [
            {1, 3},
            {4, 6},
            {1}
        ]

        map_score = RankingMetrics.mean_average_precision_at_k(all_recommended, all_relevant, k=3)

        # Calculate expected MAP
        ap_scores = [
            RankingMetrics.average_precision_at_k(rec, rel, k=3)
            for rec, rel in zip(all_recommended, all_relevant)
        ]
        expected_map = np.mean(ap_scores)

        assert map_score == pytest.approx(expected_map)

        # Empty lists
        assert RankingMetrics.mean_average_precision_at_k([], [], k=3) == 0.0

    def test_dcg_at_k(self):
        """Test DCG@K calculation."""
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 3, 5}

        dcg = RankingMetrics.dcg_at_k(recommended, relevant, k=5)

        # DCG = 1/log2(2) + 1/log2(4) + 1/log2(6)
        expected_dcg = 1.0/np.log2(2) + 1.0/np.log2(4) + 1.0/np.log2(6)
        assert dcg == pytest.approx(expected_dcg)

    def test_ndcg_at_k(self):
        """Test NDCG@K calculation."""
        # Perfect ranking
        recommended = [1, 3, 5, 2, 4]
        relevant = {1, 3, 5}

        ndcg = RankingMetrics.ndcg_at_k(recommended, relevant, k=3)
        assert ndcg == pytest.approx(1.0)

        # Random ranking
        recommended = [2, 1, 4, 3, 5]
        ndcg = RankingMetrics.ndcg_at_k(recommended, relevant, k=5)
        assert 0 <= ndcg <= 1.0

        # Empty relevant set
        assert RankingMetrics.ndcg_at_k(recommended, set(), k=5) == 0.0

    def test_mean_ndcg_at_k(self):
        """Test Mean NDCG@K calculation."""
        all_recommended = [
            [1, 2, 3],
            [4, 5, 6]
        ]
        all_relevant = [
            {1, 3},
            {4, 6}
        ]

        mean_ndcg = RankingMetrics.mean_ndcg_at_k(all_recommended, all_relevant, k=3)

        # Calculate expected mean NDCG
        ndcg_scores = [
            RankingMetrics.ndcg_at_k(rec, rel, k=3)
            for rec, rel in zip(all_recommended, all_relevant)
        ]
        expected_mean_ndcg = np.mean(ndcg_scores)

        assert mean_ndcg == pytest.approx(expected_mean_ndcg)

    def test_reciprocal_rank(self):
        """Test Reciprocal Rank calculation."""
        # First relevant item at position 1
        recommended = [1, 2, 3, 4, 5]
        relevant = {1, 3}
        assert RankingMetrics.reciprocal_rank(recommended, relevant) == pytest.approx(1.0)

        # First relevant item at position 3
        recommended = [2, 4, 1, 3, 5]
        assert RankingMetrics.reciprocal_rank(recommended, relevant) == pytest.approx(1/3)

        # No relevant items
        recommended = [2, 4, 6, 8]
        relevant = {1, 3, 5}
        assert RankingMetrics.reciprocal_rank(recommended, relevant) == 0.0

    def test_mean_reciprocal_rank(self):
        """Test Mean Reciprocal Rank calculation."""
        all_recommended = [
            [1, 2, 3],
            [2, 4, 1],
            [3, 5, 7]
        ]
        all_relevant = [
            {1},
            {1},
            {1}
        ]

        mrr = RankingMetrics.mean_reciprocal_rank(all_recommended, all_relevant)

        # Expected: (1.0 + 1/3 + 0.0) / 3
        expected_mrr = (1.0 + 1/3 + 0.0) / 3
        assert mrr == pytest.approx(expected_mrr)

    def test_hit_rate_at_k(self):
        """Test Hit Rate@K calculation."""
        recommended = [1, 2, 3]
        relevant = {3, 4, 5}

        # Hit at position 3
        assert RankingMetrics.hit_rate_at_k(recommended, relevant, k=3) == 1.0

        # No hit in top 2
        assert RankingMetrics.hit_rate_at_k(recommended, relevant, k=2) == 0.0

        # No relevant items
        assert RankingMetrics.hit_rate_at_k(recommended, set(), k=3) == 0.0

    def test_coverage(self):
        """Test catalog coverage calculation."""
        all_recommended = [
            [1, 2, 3],
            [2, 3, 4],
            [3, 4, 5]
        ]
        n_items = 10

        coverage = RankingMetrics.coverage(all_recommended, n_items)

        # Unique items recommended: {1, 2, 3, 4, 5} = 5 items
        # Coverage: 5/10 = 0.5
        assert coverage == pytest.approx(0.5)

    def test_diversity(self):
        """Test diversity calculation."""
        # High diversity: all unique items
        all_recommended = [
            [1, 2, 3],
            [4, 5, 6]
        ]
        diversity = RankingMetrics.diversity(all_recommended)
        assert diversity == pytest.approx(1.0)

        # Lower diversity: some duplicates
        all_recommended = [
            [1, 1, 1],
            [2, 2, 2]
        ]
        diversity = RankingMetrics.diversity(all_recommended)
        assert diversity == pytest.approx(1/3)


class TestOnlineEvaluator:
    """Test suite for OnlineEvaluator."""

    def test_init(self):
        """Test OnlineEvaluator initialization."""
        evaluator = OnlineEvaluator()
        assert evaluator.metrics_history == []

    def test_ab_test_comparison_structure(self):
        """Test A/B test comparison returns proper structure."""
        evaluator = OnlineEvaluator()

        # Mock model class
        class MockModel:
            def recommend(self, user_idx, n):
                return [(i, 0.5) for i in range(n)]

        model_a = MockModel()
        model_b = MockModel()
        test_users = [0, 1, 2]
        test_data = {
            0: {0, 1},
            1: {1, 2},
            2: {2, 3}
        }

        results = evaluator.ab_test_comparison(model_a, model_b, test_users, test_data, k=3)

        # Check structure
        assert 'model_a' in results
        assert 'model_b' in results
        assert 'p_values' in results

        # Check metrics
        for model_name in ['model_a', 'model_b']:
            assert 'precision' in results[model_name]
            assert 'recall' in results[model_name]
            assert 'ndcg' in results[model_name]
