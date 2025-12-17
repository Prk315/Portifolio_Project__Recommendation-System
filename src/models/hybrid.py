import numpy as np
from typing import List, Tuple, Optional, Dict
from scipy.sparse import csr_matrix
import warnings
warnings.filterwarnings('ignore')


class HybridRecommender:
    """
    Hybrid recommendation system combining multiple models.
    Supports weighted averaging, rank fusion, and cascading strategies.
    """

    def __init__(self, models: List, weights: Optional[List[float]] = None, strategy: str = 'weighted'):
        """
        Initialize hybrid recommender.

        Args:
            models: List of recommendation models
            weights: Weights for each model (for weighted strategy)
            strategy: Combination strategy ('weighted', 'rank_fusion', 'cascade')
        """
        self.models = models
        self.strategy = strategy

        if weights is None:
            self.weights = [1.0 / len(models)] * len(models)
        else:
            if len(weights) != len(models):
                raise ValueError("Number of weights must match number of models")
            # Normalize weights
            total = sum(weights)
            self.weights = [w / total for w in weights]

    def recommend(
        self,
        user_idx: int,
        n: int = 10,
        exclude_interacted: bool = True
    ) -> List[Tuple[int, float]]:
        """
        Generate hybrid recommendations.

        Args:
            user_idx: User index
            n: Number of recommendations
            exclude_interacted: Whether to exclude already interacted items

        Returns:
            List of (item_idx, score) tuples
        """
        if self.strategy == 'weighted':
            return self._weighted_recommendations(user_idx, n, exclude_interacted)
        elif self.strategy == 'rank_fusion':
            return self._rank_fusion_recommendations(user_idx, n, exclude_interacted)
        elif self.strategy == 'cascade':
            return self._cascade_recommendations(user_idx, n, exclude_interacted)
        else:
            raise ValueError(f"Unknown strategy: {self.strategy}")

    def _weighted_recommendations(
        self,
        user_idx: int,
        n: int,
        exclude_interacted: bool
    ) -> List[Tuple[int, float]]:
        """
        Weighted average of scores from multiple models.
        """
        all_scores = {}

        # Get recommendations from each model
        for model, weight in zip(self.models, self.weights):
            recs = model.recommend(user_idx, n=n * 2, exclude_interacted=exclude_interacted)

            for item_idx, score in recs:
                if item_idx not in all_scores:
                    all_scores[item_idx] = 0.0
                all_scores[item_idx] += score * weight

        # Sort by weighted score
        sorted_items = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)

        return sorted_items[:n]

    def _rank_fusion_recommendations(
        self,
        user_idx: int,
        n: int,
        exclude_interacted: bool
    ) -> List[Tuple[int, float]]:
        """
        Reciprocal rank fusion: combines rankings from multiple models.
        Score = sum(1 / (k + rank)) for each model.
        """
        all_scores = {}
        k = 60  # Constant for rank fusion

        # Get recommendations from each model
        for model, weight in zip(self.models, self.weights):
            recs = model.recommend(user_idx, n=n * 2, exclude_interacted=exclude_interacted)

            for rank, (item_idx, _) in enumerate(recs, start=1):
                if item_idx not in all_scores:
                    all_scores[item_idx] = 0.0
                # Reciprocal rank fusion with weight
                all_scores[item_idx] += weight * (1.0 / (k + rank))

        # Sort by fusion score
        sorted_items = sorted(all_scores.items(), key=lambda x: x[1], reverse=True)

        return sorted_items[:n]

    def _cascade_recommendations(
        self,
        user_idx: int,
        n: int,
        exclude_interacted: bool
    ) -> List[Tuple[int, float]]:
        """
        Cascade strategy: use first model, fill gaps with second model, etc.
        Useful for handling cold start with fallback models.
        """
        recommendations = []
        seen_items = set()

        # Try each model in order
        for model in self.models:
            if len(recommendations) >= n:
                break

            recs = model.recommend(user_idx, n=n * 2, exclude_interacted=exclude_interacted)

            for item_idx, score in recs:
                if item_idx not in seen_items:
                    recommendations.append((item_idx, score))
                    seen_items.add(item_idx)

                if len(recommendations) >= n:
                    break

        return recommendations[:n]

    def optimize_weights(
        self,
        validation_data: List[Tuple[int, int, float]],
        metric: str = 'rmse'
    ):
        """
        Optimize model weights using validation data.

        Args:
            validation_data: List of (user_idx, item_idx, rating) tuples
            metric: Metric to optimize ('rmse', 'mae')
        """
        from scipy.optimize import minimize

        def objective(weights):
            self.weights = weights / weights.sum()  # Normalize
            errors = []

            for user_idx, item_idx, true_rating in validation_data:
                # Get predictions from all models
                pred_scores = []
                for model in self.models:
                    try:
                        pred = model.predict(user_idx, item_idx)
                        pred_scores.append(pred)
                    except:
                        pred_scores.append(0.0)

                # Weighted combination
                weighted_pred = sum(w * p for w, p in zip(self.weights, pred_scores))
                errors.append(abs(weighted_pred - true_rating) ** 2 if metric == 'rmse' else abs(weighted_pred - true_rating))

            return np.mean(errors)

        # Initial weights
        x0 = np.array(self.weights)

        # Constraints: weights sum to 1, all non-negative
        constraints = {'type': 'eq', 'fun': lambda x: np.sum(x) - 1}
        bounds = [(0, 1) for _ in range(len(self.models))]

        # Optimize
        result = minimize(objective, x0, method='SLSQP', bounds=bounds, constraints=constraints)

        if result.success:
            self.weights = result.x / result.x.sum()
            print(f"Optimized weights: {self.weights}")
        else:
            print("Weight optimization failed, keeping current weights")


class ColdStartHandler:
    """
    Handles cold start problem for new users and items.
    """

    def __init__(self, main_model, fallback_strategy: str = 'popular'):
        """
        Initialize cold start handler.

        Args:
            main_model: Main recommendation model
            fallback_strategy: Strategy for cold start ('popular', 'random', 'content')
        """
        self.main_model = main_model
        self.fallback_strategy = fallback_strategy
        self.popular_items = None
        self.item_features = None

    def set_popular_items(self, interaction_matrix: csr_matrix, n: int = 100):
        """
        Compute and store popular items for fallback.

        Args:
            interaction_matrix: User-item interaction matrix
            n: Number of popular items to store
        """
        # Count interactions per item
        item_counts = np.array(interaction_matrix.sum(axis=0)).flatten()
        popular_indices = np.argsort(item_counts)[-n:][::-1]

        self.popular_items = [
            (int(idx), float(item_counts[idx]))
            for idx in popular_indices
        ]

    def set_item_features(self, item_features: np.ndarray):
        """
        Set item content features for content-based fallback.

        Args:
            item_features: Matrix of item features (n_items, n_features)
        """
        self.item_features = item_features

    def recommend(
        self,
        user_idx: int,
        n: int = 10,
        user_is_new: bool = False,
        user_features: Optional[np.ndarray] = None
    ) -> List[Tuple[int, float]]:
        """
        Generate recommendations with cold start handling.

        Args:
            user_idx: User index
            n: Number of recommendations
            user_is_new: Whether user is new (cold start)
            user_features: User features for content-based recommendations

        Returns:
            List of (item_idx, score) tuples
        """
        if not user_is_new:
            try:
                return self.main_model.recommend(user_idx, n=n)
            except:
                user_is_new = True

        # Cold start fallback
        if self.fallback_strategy == 'popular':
            return self.popular_items[:n] if self.popular_items else []

        elif self.fallback_strategy == 'content' and user_features is not None and self.item_features is not None:
            # Content-based recommendations using user features
            scores = np.dot(self.item_features, user_features)
            top_items = np.argsort(scores)[-n:][::-1]
            return [(int(idx), float(scores[idx])) for idx in top_items]

        elif self.fallback_strategy == 'random':
            # Random recommendations
            n_items = self.item_features.shape[0] if self.item_features is not None else 1000
            random_items = np.random.choice(n_items, size=n, replace=False)
            return [(int(idx), 1.0) for idx in random_items]

        else:
            return self.popular_items[:n] if self.popular_items else []
