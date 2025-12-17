import numpy as np
from scipy.sparse import csr_matrix
from sklearn.metrics.pairwise import cosine_similarity
from typing import List, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


class UserKNN:
    """
    User-based collaborative filtering using K-Nearest Neighbors.
    Recommends items based on similar users' preferences.
    """

    def __init__(self, k: int = 20, similarity: str = 'cosine'):
        """
        Initialize User-based KNN.

        Args:
            k: Number of nearest neighbors to consider
            similarity: Similarity metric ('cosine', 'pearson')
        """
        self.k = k
        self.similarity = similarity
        self.user_similarity_matrix = None
        self.interaction_matrix = None

    def fit(self, interaction_matrix: csr_matrix):
        """
        Fit the model by computing user similarity matrix.

        Args:
            interaction_matrix: User-item interaction matrix (n_users, n_items)
        """
        self.interaction_matrix = interaction_matrix

        # Compute user-user similarity
        if self.similarity == 'cosine':
            self.user_similarity_matrix = cosine_similarity(interaction_matrix, dense_output=False)
        else:
            raise ValueError(f"Similarity {self.similarity} not supported")

        # Zero out self-similarity
        self.user_similarity_matrix.setdiag(0)

        print(f"User similarity matrix computed: {self.user_similarity_matrix.shape}")

    def predict(self, user_idx: int, item_idx: int) -> float:
        """
        Predict rating for a user-item pair.

        Args:
            user_idx: User index
            item_idx: Item index

        Returns:
            Predicted rating
        """
        # Get k most similar users
        user_sims = self.user_similarity_matrix[user_idx].toarray().flatten()
        top_k_users = np.argsort(user_sims)[-self.k:]

        # Get ratings from similar users
        ratings = self.interaction_matrix[top_k_users, item_idx].toarray().flatten()
        sims = user_sims[top_k_users]

        # Filter users who rated this item
        mask = ratings > 0
        if not mask.any():
            return 0.0

        # Weighted average
        weighted_sum = np.sum(ratings[mask] * sims[mask])
        sim_sum = np.sum(sims[mask])

        if sim_sum == 0:
            return 0.0

        return weighted_sum / sim_sum

    def recommend(self, user_idx: int, n: int = 10, exclude_interacted: bool = True) -> List[Tuple[int, float]]:
        """
        Generate top-N recommendations for a user.

        Args:
            user_idx: User index
            n: Number of recommendations
            exclude_interacted: Whether to exclude already interacted items

        Returns:
            List of (item_idx, score) tuples
        """
        # Get all items
        n_items = self.interaction_matrix.shape[1]

        # Compute scores for all items
        scores = np.zeros(n_items)

        for item_idx in range(n_items):
            scores[item_idx] = self.predict(user_idx, item_idx)

        # Exclude already interacted items
        if exclude_interacted:
            interacted_items = self.interaction_matrix[user_idx].indices
            scores[interacted_items] = -np.inf

        # Get top-N
        top_items = np.argsort(scores)[-n:][::-1]
        recommendations = [(int(item_idx), float(scores[item_idx])) for item_idx in top_items]

        return recommendations


class ItemKNN:
    """
    Item-based collaborative filtering using K-Nearest Neighbors.
    Recommends items similar to those the user has interacted with.
    """

    def __init__(self, k: int = 20, similarity: str = 'cosine'):
        """
        Initialize Item-based KNN.

        Args:
            k: Number of nearest neighbors to consider
            similarity: Similarity metric ('cosine', 'pearson')
        """
        self.k = k
        self.similarity = similarity
        self.item_similarity_matrix = None
        self.interaction_matrix = None

    def fit(self, interaction_matrix: csr_matrix):
        """
        Fit the model by computing item similarity matrix.

        Args:
            interaction_matrix: User-item interaction matrix (n_users, n_items)
        """
        self.interaction_matrix = interaction_matrix

        # Compute item-item similarity (transpose to get item vectors)
        if self.similarity == 'cosine':
            self.item_similarity_matrix = cosine_similarity(
                interaction_matrix.T,
                dense_output=False
            )
        else:
            raise ValueError(f"Similarity {self.similarity} not supported")

        # Zero out self-similarity
        self.item_similarity_matrix.setdiag(0)

        print(f"Item similarity matrix computed: {self.item_similarity_matrix.shape}")

    def predict(self, user_idx: int, item_idx: int) -> float:
        """
        Predict rating for a user-item pair.

        Args:
            user_idx: User index
            item_idx: Item index

        Returns:
            Predicted rating
        """
        # Get k most similar items
        item_sims = self.item_similarity_matrix[item_idx].toarray().flatten()
        top_k_items = np.argsort(item_sims)[-self.k:]

        # Get user's ratings for similar items
        ratings = self.interaction_matrix[user_idx, top_k_items].toarray().flatten()
        sims = item_sims[top_k_items]

        # Filter items that user has rated
        mask = ratings > 0
        if not mask.any():
            return 0.0

        # Weighted average
        weighted_sum = np.sum(ratings[mask] * sims[mask])
        sim_sum = np.sum(sims[mask])

        if sim_sum == 0:
            return 0.0

        return weighted_sum / sim_sum

    def recommend(self, user_idx: int, n: int = 10, exclude_interacted: bool = True) -> List[Tuple[int, float]]:
        """
        Generate top-N recommendations for a user.

        Args:
            user_idx: User index
            n: Number of recommendations
            exclude_interacted: Whether to exclude already interacted items

        Returns:
            List of (item_idx, score) tuples
        """
        # Get user's interacted items
        user_items = self.interaction_matrix[user_idx].indices
        user_ratings = self.interaction_matrix[user_idx].data

        if len(user_items) == 0:
            return []

        # Compute scores based on item similarities
        n_items = self.interaction_matrix.shape[1]
        scores = np.zeros(n_items)

        for idx, item_idx in enumerate(user_items):
            # Get similar items
            item_sims = self.item_similarity_matrix[item_idx].toarray().flatten()
            # Weight by user's rating
            scores += item_sims * user_ratings[idx]

        # Exclude already interacted items
        if exclude_interacted:
            scores[user_items] = -np.inf

        # Get top-N
        top_items = np.argsort(scores)[-n:][::-1]
        recommendations = [(int(item_idx), float(scores[item_idx])) for item_idx in top_items]

        return recommendations

    def get_similar_items(self, item_idx: int, n: int = 10) -> List[Tuple[int, float]]:
        """
        Find most similar items to a given item.

        Args:
            item_idx: Item index
            n: Number of similar items to return

        Returns:
            List of (item_idx, similarity_score) tuples
        """
        item_sims = self.item_similarity_matrix[item_idx].toarray().flatten()
        top_items = np.argsort(item_sims)[-n:][::-1]

        similar_items = [(int(idx), float(item_sims[idx])) for idx in top_items]
        return similar_items
