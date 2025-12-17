import numpy as np
from scipy.sparse import csr_matrix
from typing import List, Tuple, Optional
from implicit.als import AlternatingLeastSquares
from surprise import SVD, Dataset, Reader
from surprise.model_selection import cross_validate
import warnings
warnings.filterwarnings('ignore')


class SVDRecommender:
    """
    Singular Value Decomposition (SVD) for collaborative filtering.
    Uses the Surprise library for efficient SVD implementation.
    """

    def __init__(
        self,
        n_factors: int = 100,
        n_epochs: int = 20,
        lr_all: float = 0.005,
        reg_all: float = 0.02,
        random_state: int = 42
    ):
        """
        Initialize SVD recommender.

        Args:
            n_factors: Number of latent factors
            n_epochs: Number of training epochs
            lr_all: Learning rate for all parameters
            reg_all: Regularization term for all parameters
            random_state: Random seed
        """
        self.n_factors = n_factors
        self.n_epochs = n_epochs
        self.lr_all = lr_all
        self.reg_all = reg_all
        self.random_state = random_state

        self.model = SVD(
            n_factors=n_factors,
            n_epochs=n_epochs,
            lr_all=lr_all,
            reg_all=reg_all,
            random_state=random_state
        )

        self.trainset = None
        self.user_factors = None
        self.item_factors = None

    def fit(self, ratings_df):
        """
        Fit the SVD model.

        Args:
            ratings_df: DataFrame with columns user_idx, item_idx, rating
        """
        # Convert to Surprise format
        reader = Reader(rating_scale=(ratings_df['rating'].min(), ratings_df['rating'].max()))
        data = Dataset.load_from_df(
            ratings_df[['user_idx', 'item_idx', 'rating']],
            reader
        )

        self.trainset = data.build_full_trainset()
        self.model.fit(self.trainset)

        # Extract latent factors
        self.user_factors = np.array([self.model.pu[uid] for uid in range(self.trainset.n_users)])
        self.item_factors = np.array([self.model.qi[iid] for iid in range(self.trainset.n_items)])

        print(f"SVD model trained: {self.user_factors.shape[0]} users, {self.item_factors.shape[0]} items")

    def predict(self, user_idx: int, item_idx: int) -> float:
        """
        Predict rating for a user-item pair.

        Args:
            user_idx: User index
            item_idx: Item index

        Returns:
            Predicted rating
        """
        pred = self.model.predict(user_idx, item_idx)
        return pred.est

    def recommend(self, user_idx: int, n: int = 10, candidate_items: Optional[List[int]] = None) -> List[Tuple[int, float]]:
        """
        Generate top-N recommendations for a user.

        Args:
            user_idx: User index
            n: Number of recommendations
            candidate_items: List of candidate item indices (if None, use all items)

        Returns:
            List of (item_idx, score) tuples
        """
        if candidate_items is None:
            candidate_items = range(self.trainset.n_items)

        # Predict scores for all candidate items
        scores = []
        for item_idx in candidate_items:
            score = self.predict(user_idx, item_idx)
            scores.append((item_idx, score))

        # Sort by score
        scores.sort(key=lambda x: x[1], reverse=True)

        return scores[:n]

    def get_user_embedding(self, user_idx: int) -> np.ndarray:
        """Get latent factor embedding for a user."""
        return self.user_factors[user_idx]

    def get_item_embedding(self, item_idx: int) -> np.ndarray:
        """Get latent factor embedding for an item."""
        return self.item_factors[item_idx]


class ALSRecommender:
    """
    Alternating Least Squares (ALS) for implicit feedback.
    Optimized for binary/implicit interactions (clicks, views, etc.).
    """

    def __init__(
        self,
        factors: int = 100,
        regularization: float = 0.01,
        iterations: int = 15,
        alpha: float = 1.0,
        random_state: int = 42
    ):
        """
        Initialize ALS recommender.

        Args:
            factors: Number of latent factors
            regularization: Regularization parameter
            iterations: Number of ALS iterations
            alpha: Weight for confidence in implicit feedback
            random_state: Random seed
        """
        self.factors = factors
        self.regularization = regularization
        self.iterations = iterations
        self.alpha = alpha
        self.random_state = random_state

        self.model = AlternatingLeastSquares(
            factors=factors,
            regularization=regularization,
            iterations=iterations,
            random_state=random_state
        )

        self.interaction_matrix = None

    def fit(self, interaction_matrix: csr_matrix):
        """
        Fit the ALS model.

        Args:
            interaction_matrix: User-item interaction matrix (n_users, n_items)
        """
        self.interaction_matrix = interaction_matrix

        # Convert to implicit confidence matrix: C = 1 + alpha * R
        confidence_matrix = (interaction_matrix * self.alpha).astype('double')

        # ALS expects item-user matrix
        self.model.fit(confidence_matrix.T)

        print(f"ALS model trained with {self.factors} factors")

    def predict(self, user_idx: int, item_idx: int) -> float:
        """
        Predict score for a user-item pair.

        Args:
            user_idx: User index
            item_idx: Item index

        Returns:
            Predicted score
        """
        user_factors = self.model.user_factors[user_idx]
        item_factors = self.model.item_factors[item_idx]

        return np.dot(user_factors, item_factors)

    def recommend(
        self,
        user_idx: int,
        n: int = 10,
        filter_already_liked: bool = True
    ) -> List[Tuple[int, float]]:
        """
        Generate top-N recommendations for a user.

        Args:
            user_idx: User index
            n: Number of recommendations
            filter_already_liked: Whether to exclude already interacted items

        Returns:
            List of (item_idx, score) tuples
        """
        user_items = self.interaction_matrix[user_idx]

        # Get recommendations from implicit library
        ids, scores = self.model.recommend(
            user_idx,
            user_items,
            N=n,
            filter_already_liked_items=filter_already_liked
        )

        recommendations = [(int(item_idx), float(score)) for item_idx, score in zip(ids, scores)]

        return recommendations

    def similar_items(self, item_idx: int, n: int = 10) -> List[Tuple[int, float]]:
        """
        Find items similar to a given item.

        Args:
            item_idx: Item index
            n: Number of similar items

        Returns:
            List of (item_idx, score) tuples
        """
        ids, scores = self.model.similar_items(item_idx, N=n + 1)

        # Filter out the item itself
        similar = [(int(idx), float(score)) for idx, score in zip(ids, scores) if idx != item_idx]

        return similar[:n]

    def get_user_embedding(self, user_idx: int) -> np.ndarray:
        """Get latent factor embedding for a user."""
        return self.model.user_factors[user_idx]

    def get_item_embedding(self, item_idx: int) -> np.ndarray:
        """Get latent factor embedding for an item."""
        return self.model.item_factors[item_idx]

    def explain(self, user_idx: int, item_idx: int, user_items=None) -> List[Tuple[int, float]]:
        """
        Explain why an item was recommended by showing contributing items.

        Args:
            user_idx: User index
            item_idx: Item index
            user_items: User's interaction vector (optional)

        Returns:
            List of (contributing_item_idx, contribution_score) tuples
        """
        if user_items is None:
            user_items = self.interaction_matrix[user_idx]

        # Get explanation from implicit library
        explanation = self.model.explain(user_idx, user_items, item_idx)

        contributions = [
            (int(idx), float(score))
            for idx, score in zip(explanation[0], explanation[1])
        ]

        return contributions
