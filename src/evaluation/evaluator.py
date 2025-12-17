import numpy as np
import pandas as pd
from typing import Dict, List, Set, Tuple
from scipy.sparse import csr_matrix
from .metrics import RankingMetrics
import warnings
warnings.filterwarnings('ignore')


class RecommenderEvaluator:
    """
    Complete evaluation framework for recommendation systems.
    """

    def __init__(self, k_values: List[int] = [5, 10, 20]):
        """
        Initialize evaluator.

        Args:
            k_values: List of K values for top-K metrics
        """
        self.k_values = k_values
        self.metrics = RankingMetrics()

    def evaluate_model(
        self,
        model,
        test_data: pd.DataFrame,
        rating_threshold: float = 4.0,
        n_items: int = None
    ) -> Dict[str, float]:
        """
        Comprehensive evaluation of a recommendation model.

        Args:
            model: Recommendation model with recommend() method
            test_data: Test DataFrame with user_idx, item_idx, rating
            rating_threshold: Minimum rating to consider as relevant
            n_items: Total number of items (for coverage calculation)

        Returns:
            Dictionary with all evaluation metrics
        """
        # Prepare test data
        user_relevant_items = self._prepare_test_data(test_data, rating_threshold)

        results = {}

        # Evaluate for each K
        for k in self.k_values:
            print(f"Evaluating metrics @{k}...")

            all_recommended = []
            all_relevant = []

            for user_idx, relevant_items in user_relevant_items.items():
                try:
                    # Get recommendations
                    recs = model.recommend(user_idx, n=k)
                    recommended = [item for item, _ in recs]

                    all_recommended.append(recommended)
                    all_relevant.append(relevant_items)

                except Exception as e:
                    # Skip users that fail
                    continue

            # Compute metrics
            results[f'precision@{k}'] = np.mean([
                self.metrics.precision_at_k(rec, rel, k)
                for rec, rel in zip(all_recommended, all_relevant)
            ])

            results[f'recall@{k}'] = np.mean([
                self.metrics.recall_at_k(rec, rel, k)
                for rec, rel in zip(all_recommended, all_relevant)
            ])

            results[f'f1@{k}'] = np.mean([
                self.metrics.f1_at_k(rec, rel, k)
                for rec, rel in zip(all_recommended, all_relevant)
            ])

            results[f'map@{k}'] = self.metrics.mean_average_precision_at_k(
                all_recommended, all_relevant, k
            )

            results[f'ndcg@{k}'] = self.metrics.mean_ndcg_at_k(
                all_recommended, all_relevant, k
            )

            results[f'hit_rate@{k}'] = np.mean([
                self.metrics.hit_rate_at_k(rec, rel, k)
                for rec, rel in zip(all_recommended, all_relevant)
            ])

        # Overall metrics (not K-dependent)
        results['mrr'] = self.metrics.mean_reciprocal_rank(all_recommended, all_relevant)

        if n_items is not None:
            results['coverage'] = self.metrics.coverage(all_recommended, n_items)

        results['diversity'] = self.metrics.diversity(all_recommended)

        return results

    def _prepare_test_data(
        self,
        test_data: pd.DataFrame,
        rating_threshold: float
    ) -> Dict[int, Set[int]]:
        """
        Prepare test data by creating user -> relevant items mapping.

        Args:
            test_data: Test DataFrame
            rating_threshold: Minimum rating for relevance

        Returns:
            Dictionary mapping user_idx to set of relevant item indices
        """
        user_relevant_items = {}

        for _, row in test_data.iterrows():
            user_idx = row['user_idx']
            item_idx = row['item_idx']
            rating = row['rating']

            if rating >= rating_threshold:
                if user_idx not in user_relevant_items:
                    user_relevant_items[user_idx] = set()
                user_relevant_items[user_idx].add(item_idx)

        return user_relevant_items

    def compare_models(
        self,
        models: Dict[str, any],
        test_data: pd.DataFrame,
        rating_threshold: float = 4.0
    ) -> pd.DataFrame:
        """
        Compare multiple models side by side.

        Args:
            models: Dictionary of model_name -> model
            test_data: Test DataFrame
            rating_threshold: Minimum rating for relevance

        Returns:
            DataFrame with comparison results
        """
        results = {}

        for model_name, model in models.items():
            print(f"\nEvaluating {model_name}...")
            model_results = self.evaluate_model(model, test_data, rating_threshold)
            results[model_name] = model_results

        # Convert to DataFrame for easy comparison
        comparison_df = pd.DataFrame(results).T

        return comparison_df

    def cross_validate(
        self,
        model_class,
        data: pd.DataFrame,
        n_folds: int = 5,
        rating_threshold: float = 4.0,
        **model_params
    ) -> Dict[str, List[float]]:
        """
        Perform k-fold cross-validation.

        Args:
            model_class: Model class to instantiate
            data: Full dataset
            n_folds: Number of folds
            rating_threshold: Minimum rating for relevance
            **model_params: Parameters to pass to model constructor

        Returns:
            Dictionary with metrics for each fold
        """
        from sklearn.model_selection import KFold

        kf = KFold(n_splits=n_folds, shuffle=True, random_state=42)
        fold_results = {f'fold_{i}': {} for i in range(n_folds)}

        for fold_idx, (train_idx, test_idx) in enumerate(kf.split(data)):
            print(f"\nFold {fold_idx + 1}/{n_folds}")

            train_data = data.iloc[train_idx]
            test_data = data.iloc[test_idx]

            # Train model
            model = model_class(**model_params)

            # Depending on model type, fit differently
            try:
                # For models that need interaction matrix
                from ..data.preprocessor import DataPreprocessor
                preprocessor = DataPreprocessor()
                train_encoded = preprocessor.encode_ids(train_data)
                interaction_matrix = preprocessor.create_interaction_matrix(train_encoded)
                model.fit(interaction_matrix)
            except:
                try:
                    # For models that need DataFrame
                    model.fit(train_data)
                except Exception as e:
                    print(f"Error fitting model: {e}")
                    continue

            # Evaluate
            results = self.evaluate_model(model, test_data, rating_threshold)
            fold_results[f'fold_{fold_idx}'] = results

        # Compute average and std across folds
        summary = {}
        metric_names = list(fold_results['fold_0'].keys())

        for metric in metric_names:
            values = [fold_results[f'fold_{i}'][metric] for i in range(n_folds)]
            summary[f'{metric}_mean'] = np.mean(values)
            summary[f'{metric}_std'] = np.std(values)

        return summary

    def leave_one_out_evaluation(
        self,
        model,
        user_interactions: Dict[int, List[int]],
        k: int = 10
    ) -> Dict[str, float]:
        """
        Leave-one-out evaluation: hold out one item per user.

        Args:
            model: Recommendation model
            user_interactions: Dict mapping user_idx to list of item indices
            k: Number of recommendations

        Returns:
            Dictionary with evaluation metrics
        """
        all_recommended = []
        all_relevant = []

        for user_idx, items in user_interactions.items():
            if len(items) < 2:
                continue

            # Hold out last item
            relevant_item = items[-1]

            try:
                # Get recommendations
                recs = model.recommend(user_idx, n=k)
                recommended = [item for item, _ in recs]

                all_recommended.append(recommended)
                all_relevant.append({relevant_item})

            except:
                continue

        # Compute metrics
        results = {
            f'precision@{k}': np.mean([
                self.metrics.precision_at_k(rec, rel, k)
                for rec, rel in zip(all_recommended, all_relevant)
            ]),
            f'recall@{k}': np.mean([
                self.metrics.recall_at_k(rec, rel, k)
                for rec, rel in zip(all_recommended, all_relevant)
            ]),
            f'hit_rate@{k}': np.mean([
                self.metrics.hit_rate_at_k(rec, rel, k)
                for rec, rel in zip(all_recommended, all_relevant)
            ]),
            'mrr': self.metrics.mean_reciprocal_rank(all_recommended, all_relevant)
        }

        return results
