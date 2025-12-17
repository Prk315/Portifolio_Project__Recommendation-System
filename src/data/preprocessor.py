import numpy as np
import pandas as pd
from typing import Tuple, Dict, Optional
from sklearn.model_selection import train_test_split
from scipy.sparse import csr_matrix


class DataPreprocessor:
    """
    Preprocessor for recommendation data.
    Handles train/test splitting, user/item encoding, and sparse matrix creation.
    """

    def __init__(self, min_ratings_per_user: int = 5, min_ratings_per_item: int = 5):
        """
        Initialize the preprocessor.

        Args:
            min_ratings_per_user: Minimum number of ratings per user to keep
            min_ratings_per_item: Minimum number of ratings per item to keep
        """
        self.min_ratings_per_user = min_ratings_per_user
        self.min_ratings_per_item = min_ratings_per_item
        self.user_encoder = {}
        self.item_encoder = {}
        self.user_decoder = {}
        self.item_decoder = {}

    def filter_data(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Filter data to remove users and items with too few ratings.

        Args:
            df: DataFrame with columns userId, itemId/movieId, rating

        Returns:
            Filtered DataFrame
        """
        # Ensure consistent column names
        if 'movieId' in df.columns:
            df = df.rename(columns={'movieId': 'itemId'})

        print(f"Initial data size: {len(df)}")

        while True:
            start_len = len(df)

            # Filter users
            user_counts = df['userId'].value_counts()
            valid_users = user_counts[user_counts >= self.min_ratings_per_user].index
            df = df[df['userId'].isin(valid_users)]

            # Filter items
            item_counts = df['itemId'].value_counts()
            valid_items = item_counts[item_counts >= self.min_ratings_per_item].index
            df = df[df['itemId'].isin(valid_items)]

            # Stop if no change
            if len(df) == start_len:
                break

        print(f"Filtered data size: {len(df)}")
        print(f"Users: {df['userId'].nunique()}, Items: {df['itemId'].nunique()}")

        return df.reset_index(drop=True)

    def encode_ids(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Encode user and item IDs to consecutive integers starting from 0.

        Args:
            df: DataFrame with userId and itemId columns

        Returns:
            DataFrame with encoded IDs
        """
        df = df.copy()

        # Create encoders
        unique_users = df['userId'].unique()
        unique_items = df['itemId'].unique()

        self.user_encoder = {user_id: idx for idx, user_id in enumerate(unique_users)}
        self.item_encoder = {item_id: idx for idx, item_id in enumerate(unique_items)}

        # Create decoders
        self.user_decoder = {idx: user_id for user_id, idx in self.user_encoder.items()}
        self.item_decoder = {idx: item_id for item_id, idx in self.item_encoder.items()}

        # Apply encoding
        df['user_idx'] = df['userId'].map(self.user_encoder)
        df['item_idx'] = df['itemId'].map(self.item_encoder)

        return df

    def create_interaction_matrix(self, df: pd.DataFrame, implicit: bool = False) -> csr_matrix:
        """
        Create sparse user-item interaction matrix.

        Args:
            df: DataFrame with user_idx, item_idx, and rating columns
            implicit: If True, convert ratings to binary (1 for any interaction)

        Returns:
            Sparse CSR matrix of shape (n_users, n_items)
        """
        if implicit:
            values = np.ones(len(df))
        else:
            values = df['rating'].values

        n_users = df['user_idx'].max() + 1
        n_items = df['item_idx'].max() + 1

        matrix = csr_matrix(
            (values, (df['user_idx'].values, df['item_idx'].values)),
            shape=(n_users, n_items)
        )

        return matrix

    def temporal_split(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        val_size: float = 0.1
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
        """
        Split data temporally: train on earlier interactions, test on later.
        This is crucial for proper evaluation of recommendation systems.

        Args:
            df: DataFrame with timestamp column
            test_size: Fraction of data for test set
            val_size: Fraction of data for validation set

        Returns:
            Tuple of (train_df, val_df, test_df)
        """
        df = df.sort_values('timestamp').reset_index(drop=True)

        n = len(df)
        test_start = int(n * (1 - test_size - val_size))
        val_start = int(n * (1 - test_size))

        train_df = df.iloc[:test_start].copy()
        val_df = df.iloc[test_start:val_start].copy()
        test_df = df.iloc[val_start:].copy()

        print(f"Train size: {len(train_df)}, Val size: {len(val_df)}, Test size: {len(test_df)}")

        return train_df, val_df, test_df

    def user_based_split(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42
    ) -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Split data by holding out a fraction of each user's ratings.
        Useful for leave-one-out evaluation.

        Args:
            df: DataFrame with userId column
            test_size: Fraction of each user's ratings for test
            random_state: Random seed

        Returns:
            Tuple of (train_df, test_df)
        """
        train_list = []
        test_list = []

        for user_id in df['userId'].unique():
            user_data = df[df['userId'] == user_id]

            if len(user_data) < 2:
                train_list.append(user_data)
                continue

            # Sort by timestamp to maintain temporal order
            if 'timestamp' in user_data.columns:
                user_data = user_data.sort_values('timestamp')

            split_idx = int(len(user_data) * (1 - test_size))
            train_list.append(user_data.iloc[:split_idx])
            test_list.append(user_data.iloc[split_idx:])

        train_df = pd.concat(train_list, ignore_index=True)
        test_df = pd.concat(test_list, ignore_index=True)

        print(f"Train size: {len(train_df)}, Test size: {len(test_df)}")

        return train_df, test_df

    def get_stats(self, df: pd.DataFrame) -> Dict:
        """
        Get statistics about the dataset.

        Args:
            df: DataFrame with rating data

        Returns:
            Dictionary with dataset statistics
        """
        stats = {
            'n_ratings': len(df),
            'n_users': df['userId'].nunique(),
            'n_items': df['itemId'].nunique() if 'itemId' in df.columns else df['movieId'].nunique(),
            'sparsity': 1 - (len(df) / (df['userId'].nunique() *
                           (df['itemId'].nunique() if 'itemId' in df.columns else df['movieId'].nunique()))),
            'avg_ratings_per_user': df.groupby('userId').size().mean(),
            'avg_ratings_per_item': df.groupby('itemId' if 'itemId' in df.columns else 'movieId').size().mean(),
            'rating_mean': df['rating'].mean(),
            'rating_std': df['rating'].std(),
        }

        return stats
