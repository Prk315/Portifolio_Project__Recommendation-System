"""
Training script for recommendation models.
Demonstrates end-to-end workflow: data loading, preprocessing, training, and saving.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data import MovieLensLoader, DataPreprocessor
from src.models import UserKNN, ItemKNN, ALSRecommender, SVDRecommender
from src.serving.model_saver import ModelSaver
import warnings
warnings.filterwarnings('ignore')


def main():
    print("=" * 80)
    print("RECOMMENDATION ENGINE - MODEL TRAINING")
    print("=" * 80)

    # 1. Load Data
    print("\n[1/5] Loading MovieLens data...")
    loader = MovieLensLoader(data_dir='data/raw')
    ratings, movies = loader.load_all(version='latest-small')
    print(f"Loaded {len(ratings)} ratings for {movies['movieId'].nunique()} movies")

    # 2. Preprocess
    print("\n[2/5] Preprocessing data...")
    preprocessor = DataPreprocessor(min_ratings_per_user=5, min_ratings_per_item=5)

    # Filter
    ratings_filtered = preprocessor.filter_data(ratings)

    # Encode IDs
    ratings_encoded = preprocessor.encode_ids(ratings_filtered)

    # Temporal split
    train_df, val_df, test_df = preprocessor.temporal_split(
        ratings_encoded,
        test_size=0.2,
        val_size=0.1
    )

    # Get statistics
    stats = preprocessor.get_stats(train_df)
    print(f"Dataset stats:")
    print(f"  Users: {stats['n_users']}")
    print(f"  Items: {stats['n_items']}")
    print(f"  Sparsity: {stats['sparsity']:.4f}")
    print(f"  Avg ratings/user: {stats['avg_ratings_per_user']:.2f}")

    # 3. Create interaction matrices
    print("\n[3/5] Creating interaction matrices...")
    train_explicit = preprocessor.create_interaction_matrix(train_df, implicit=False)
    train_implicit = preprocessor.create_interaction_matrix(train_df, implicit=True)
    print(f"Explicit matrix shape: {train_explicit.shape}")
    print(f"Implicit matrix shape: {train_implicit.shape}")

    # 4. Train Models
    print("\n[4/5] Training models...")

    models = {}

    # User-based KNN
    print("\n  Training User-based KNN...")
    user_knn = UserKNN(k=20)
    user_knn.fit(train_explicit)
    models['user_knn'] = user_knn

    # Item-based KNN
    print("  Training Item-based KNN...")
    item_knn = ItemKNN(k=20)
    item_knn.fit(train_explicit)
    models['item_knn'] = item_knn

    # ALS (Implicit)
    print("  Training ALS (Implicit Feedback)...")
    als_model = ALSRecommender(factors=64, regularization=0.01, iterations=15)
    als_model.fit(train_implicit)
    models['als'] = als_model

    # SVD
    print("  Training SVD...")
    svd_model = SVDRecommender(n_factors=64, n_epochs=20, lr_all=0.005, reg_all=0.02)
    svd_model.fit(train_df)
    models['svd'] = svd_model

    print(f"\nTrained {len(models)} models successfully!")

    # 5. Save Models
    print("\n[5/5] Saving models...")
    save_dir = Path('models/saved_models')
    save_dir.mkdir(parents=True, exist_ok=True)

    for name, model in models.items():
        save_path = save_dir / f"{name}_model.pkl"
        ModelSaver.save_model(
            model=model,
            save_path=str(save_path),
            model_name=name,
            metadata={'dataset': 'MovieLens-latest-small', 'train_size': len(train_df)},
            user_decoder=preprocessor.user_decoder,
            item_decoder=preprocessor.item_decoder
        )

    # Save preprocessor separately
    import pickle
    with open(save_dir / 'preprocessor.pkl', 'wb') as f:
        pickle.dump(preprocessor, f)
    print("Preprocessor saved")

    print("\n" + "=" * 80)
    print("TRAINING COMPLETE!")
    print("=" * 80)
    print(f"\nModels saved to: {save_dir}")
    print("\nNext steps:")
    print("  1. Run 'python examples/evaluate_models.py' to evaluate models")
    print("  2. Run 'python examples/demo.py' to see recommendations")
    print("  3. Start API with 'python -m src.serving.api'")


if __name__ == "__main__":
    main()
