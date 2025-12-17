import numpy as np
from typing import List, Dict, Tuple, Set
import warnings
warnings.filterwarnings('ignore')


class RankingMetrics:
    """
    Comprehensive ranking metrics for recommendation systems.
    Includes MAP@K, NDCG@K, Precision@K, Recall@K, MRR, and more.
    """

    @staticmethod
    def precision_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
        """
        Precision@K: Fraction of recommended items that are relevant.

        Args:
            recommended: List of recommended item IDs
            relevant: Set of relevant (ground truth) item IDs
            k: Number of recommendations to consider

        Returns:
            Precision@K score
        """
        if k == 0 or len(recommended) == 0:
            return 0.0

        recommended_k = recommended[:k]
        relevant_count = sum(1 for item in recommended_k if item in relevant)

        return relevant_count / k

    @staticmethod
    def recall_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
        """
        Recall@K: Fraction of relevant items that are recommended.

        Args:
            recommended: List of recommended item IDs
            relevant: Set of relevant (ground truth) item IDs
            k: Number of recommendations to consider

        Returns:
            Recall@K score
        """
        if len(relevant) == 0:
            return 0.0

        recommended_k = recommended[:k]
        relevant_count = sum(1 for item in recommended_k if item in relevant)

        return relevant_count / len(relevant)

    @staticmethod
    def f1_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
        """
        F1@K: Harmonic mean of Precision@K and Recall@K.

        Args:
            recommended: List of recommended item IDs
            relevant: Set of relevant (ground truth) item IDs
            k: Number of recommendations to consider

        Returns:
            F1@K score
        """
        precision = RankingMetrics.precision_at_k(recommended, relevant, k)
        recall = RankingMetrics.recall_at_k(recommended, relevant, k)

        if precision + recall == 0:
            return 0.0

        return 2 * (precision * recall) / (precision + recall)

    @staticmethod
    def average_precision_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
        """
        Average Precision@K: Average of precision values at each relevant item position.

        Args:
            recommended: List of recommended item IDs
            relevant: Set of relevant (ground truth) item IDs
            k: Number of recommendations to consider

        Returns:
            AP@K score
        """
        if len(relevant) == 0:
            return 0.0

        recommended_k = recommended[:k]
        score = 0.0
        num_hits = 0.0

        for i, item in enumerate(recommended_k, start=1):
            if item in relevant:
                num_hits += 1.0
                score += num_hits / i

        return score / min(len(relevant), k)

    @staticmethod
    def mean_average_precision_at_k(
        all_recommended: List[List[int]],
        all_relevant: List[Set[int]],
        k: int
    ) -> float:
        """
        Mean Average Precision@K: Mean of AP@K over all users.

        Args:
            all_recommended: List of recommendation lists for each user
            all_relevant: List of relevant item sets for each user
            k: Number of recommendations to consider

        Returns:
            MAP@K score
        """
        if len(all_recommended) == 0:
            return 0.0

        ap_scores = [
            RankingMetrics.average_precision_at_k(rec, rel, k)
            for rec, rel in zip(all_recommended, all_relevant)
        ]

        return np.mean(ap_scores)

    @staticmethod
    def dcg_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
        """
        Discounted Cumulative Gain@K.

        Args:
            recommended: List of recommended item IDs
            relevant: Set of relevant (ground truth) item IDs
            k: Number of recommendations to consider

        Returns:
            DCG@K score
        """
        recommended_k = recommended[:k]
        dcg = 0.0

        for i, item in enumerate(recommended_k, start=1):
            if item in relevant:
                # Binary relevance: 1 if relevant, 0 otherwise
                dcg += 1.0 / np.log2(i + 1)

        return dcg

    @staticmethod
    def ndcg_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
        """
        Normalized Discounted Cumulative Gain@K.

        Args:
            recommended: List of recommended item IDs
            relevant: Set of relevant (ground truth) item IDs
            k: Number of recommendations to consider

        Returns:
            NDCG@K score
        """
        dcg = RankingMetrics.dcg_at_k(recommended, relevant, k)

        # Ideal DCG: all relevant items at top
        ideal_k = min(len(relevant), k)
        idcg = sum(1.0 / np.log2(i + 2) for i in range(ideal_k))

        if idcg == 0:
            return 0.0

        return dcg / idcg

    @staticmethod
    def mean_ndcg_at_k(
        all_recommended: List[List[int]],
        all_relevant: List[Set[int]],
        k: int
    ) -> float:
        """
        Mean NDCG@K over all users.

        Args:
            all_recommended: List of recommendation lists for each user
            all_relevant: List of relevant item sets for each user
            k: Number of recommendations to consider

        Returns:
            Mean NDCG@K score
        """
        if len(all_recommended) == 0:
            return 0.0

        ndcg_scores = [
            RankingMetrics.ndcg_at_k(rec, rel, k)
            for rec, rel in zip(all_recommended, all_relevant)
        ]

        return np.mean(ndcg_scores)

    @staticmethod
    def reciprocal_rank(recommended: List[int], relevant: Set[int]) -> float:
        """
        Reciprocal Rank: 1/rank of first relevant item.

        Args:
            recommended: List of recommended item IDs
            relevant: Set of relevant (ground truth) item IDs

        Returns:
            RR score
        """
        for i, item in enumerate(recommended, start=1):
            if item in relevant:
                return 1.0 / i

        return 0.0

    @staticmethod
    def mean_reciprocal_rank(
        all_recommended: List[List[int]],
        all_relevant: List[Set[int]]
    ) -> float:
        """
        Mean Reciprocal Rank over all users.

        Args:
            all_recommended: List of recommendation lists for each user
            all_relevant: List of relevant item sets for each user

        Returns:
            MRR score
        """
        if len(all_recommended) == 0:
            return 0.0

        rr_scores = [
            RankingMetrics.reciprocal_rank(rec, rel)
            for rec, rel in zip(all_recommended, all_relevant)
        ]

        return np.mean(rr_scores)

    @staticmethod
    def hit_rate_at_k(recommended: List[int], relevant: Set[int], k: int) -> float:
        """
        Hit Rate@K: Binary indicator if any relevant item is in top-K.

        Args:
            recommended: List of recommended item IDs
            relevant: Set of relevant (ground truth) item IDs
            k: Number of recommendations to consider

        Returns:
            1.0 if hit, 0.0 otherwise
        """
        recommended_k = recommended[:k]
        return 1.0 if any(item in relevant for item in recommended_k) else 0.0

    @staticmethod
    def coverage(all_recommended: List[List[int]], n_items: int) -> float:
        """
        Catalog Coverage: Fraction of items that are ever recommended.

        Args:
            all_recommended: List of recommendation lists
            n_items: Total number of items in catalog

        Returns:
            Coverage score (0 to 1)
        """
        recommended_items = set()
        for rec_list in all_recommended:
            recommended_items.update(rec_list)

        return len(recommended_items) / n_items

    @staticmethod
    def diversity(all_recommended: List[List[int]], item_similarity_matrix=None) -> float:
        """
        Intra-list Diversity: Average dissimilarity of recommended items.

        Args:
            all_recommended: List of recommendation lists
            item_similarity_matrix: Optional item-item similarity matrix

        Returns:
            Diversity score
        """
        if item_similarity_matrix is None:
            # Use simple unique count based diversity
            diversities = [len(set(rec_list)) / len(rec_list) if len(rec_list) > 0 else 0
                          for rec_list in all_recommended]
            return np.mean(diversities)

        # Use similarity-based diversity
        diversities = []
        for rec_list in all_recommended:
            if len(rec_list) < 2:
                diversities.append(1.0)
                continue

            similarity_sum = 0.0
            count = 0
            for i in range(len(rec_list)):
                for j in range(i + 1, len(rec_list)):
                    similarity_sum += item_similarity_matrix[rec_list[i], rec_list[j]]
                    count += 1

            avg_similarity = similarity_sum / count if count > 0 else 0
            diversities.append(1 - avg_similarity)

        return np.mean(diversities)


class OnlineEvaluator:
    """
    Simulates online evaluation of recommendation systems.
    Handles temporal evaluation and A/B testing simulation.
    """

    def __init__(self):
        self.metrics_history = []

    def simulate_online_evaluation(
        self,
        model,
        test_data_stream: List[Tuple[int, int, float, int]],
        k: int = 10,
        update_frequency: int = 100
    ) -> Dict[str, List[float]]:
        """
        Simulate online evaluation with periodic updates.

        Args:
            model: Recommendation model
            test_data_stream: List of (user_idx, item_idx, rating, timestamp) tuples
            k: Number of recommendations
            update_frequency: How often to update the model

        Returns:
            Dictionary of metric histories
        """
        metrics = {
            'precision': [],
            'recall': [],
            'ndcg': [],
            'timestamp': []
        }

        for i, (user_idx, item_idx, rating, timestamp) in enumerate(test_data_stream):
            # Get recommendations
            try:
                recs = model.recommend(user_idx, n=k)
                recommended = [item for item, _ in recs]
                relevant = {item_idx} if rating >= 4.0 else set()  # Threshold for relevance

                # Compute metrics
                precision = RankingMetrics.precision_at_k(recommended, relevant, k)
                recall = RankingMetrics.recall_at_k(recommended, relevant, k)
                ndcg = RankingMetrics.ndcg_at_k(recommended, relevant, k)

                metrics['precision'].append(precision)
                metrics['recall'].append(recall)
                metrics['ndcg'].append(ndcg)
                metrics['timestamp'].append(timestamp)

            except:
                continue

            # Periodic model update (in real scenario)
            if (i + 1) % update_frequency == 0:
                print(f"Step {i + 1}: Avg NDCG@{k} = {np.mean(metrics['ndcg'][-update_frequency:]):.4f}")

        return metrics

    def ab_test_comparison(
        self,
        model_a,
        model_b,
        test_users: List[int],
        test_data: Dict[int, Set[int]],
        k: int = 10
    ) -> Dict[str, Dict[str, float]]:
        """
        Compare two models in an A/B testing scenario.

        Args:
            model_a: First model (baseline)
            model_b: Second model (variant)
            test_users: List of user indices
            test_data: Dict mapping user_idx to set of relevant items
            k: Number of recommendations

        Returns:
            Dictionary with comparison results
        """
        results = {
            'model_a': {'precision': [], 'recall': [], 'ndcg': []},
            'model_b': {'precision': [], 'recall': [], 'ndcg': []}
        }

        for user_idx in test_users:
            if user_idx not in test_data:
                continue

            relevant = test_data[user_idx]

            # Model A
            try:
                recs_a = model_a.recommend(user_idx, n=k)
                recommended_a = [item for item, _ in recs_a]

                results['model_a']['precision'].append(
                    RankingMetrics.precision_at_k(recommended_a, relevant, k)
                )
                results['model_a']['recall'].append(
                    RankingMetrics.recall_at_k(recommended_a, relevant, k)
                )
                results['model_a']['ndcg'].append(
                    RankingMetrics.ndcg_at_k(recommended_a, relevant, k)
                )
            except:
                pass

            # Model B
            try:
                recs_b = model_b.recommend(user_idx, n=k)
                recommended_b = [item for item, _ in recs_b]

                results['model_b']['precision'].append(
                    RankingMetrics.precision_at_k(recommended_b, relevant, k)
                )
                results['model_b']['recall'].append(
                    RankingMetrics.recall_at_k(recommended_b, relevant, k)
                )
                results['model_b']['ndcg'].append(
                    RankingMetrics.ndcg_at_k(recommended_b, relevant, k)
                )
            except:
                pass

        # Compute averages
        summary = {}
        for model_name in ['model_a', 'model_b']:
            summary[model_name] = {
                'precision': np.mean(results[model_name]['precision']),
                'recall': np.mean(results[model_name]['recall']),
                'ndcg': np.mean(results[model_name]['ndcg'])
            }

        # Statistical significance test (simple t-test)
        from scipy import stats
        p_values = {}
        for metric in ['precision', 'recall', 'ndcg']:
            if len(results['model_a'][metric]) > 0 and len(results['model_b'][metric]) > 0:
                _, p_value = stats.ttest_ind(
                    results['model_a'][metric],
                    results['model_b'][metric]
                )
                p_values[metric] = p_value

        summary['p_values'] = p_values

        return summary
