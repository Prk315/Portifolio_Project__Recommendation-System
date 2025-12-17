"""
Interactive demo for the recommendation engine.
Shows recommendations for sample users and similar items.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import numpy as np
from src.data import MovieLensLoader
from src.serving.model_saver import ModelSaver
import warnings
warnings.filterwarnings('ignore')


def display_recommendations(user_idx, recommendations, movies_df, item_decoder):
    """Display recommendations in a nice format."""
    print(f"\nTop-10 Recommendations for User {user_idx}:")
    print("-" * 80)

    for i, (item_idx, score) in enumerate(recommendations, 1):
        # Decode item ID
        original_item_id = item_decoder.get(item_idx, item_idx)

        # Get movie info
        movie_info = movies_df[movies_df['movieId'] == original_item_id]

        if not movie_info.empty:
            title = movie_info.iloc[0]['title']
            genres = movie_info.iloc[0].get('genres', 'N/A')
            print(f"{i:2d}. {title:50s} (Score: {score:.4f})")
            if genres != 'N/A':
                print(f"    Genres: {genres}")
        else:
            print(f"{i:2d}. Item {original_item_id:5d} (Score: {score:.4f})")


def display_similar_items(item_idx, similar_items, movies_df, item_decoder):
    """Display similar items in a nice format."""
    print(f"\nTop-10 Similar Items:")
    print("-" * 80)

    for i, (similar_idx, score) in enumerate(similar_items, 1):
        # Decode item ID
        original_item_id = item_decoder.get(similar_idx, similar_idx)

        # Get movie info
        movie_info = movies_df[movies_df['movieId'] == original_item_id]

        if not movie_info.empty:
            title = movie_info.iloc[0]['title']
            genres = movie_info.iloc[0].get('genres', 'N/A')
            print(f"{i:2d}. {title:50s} (Similarity: {score:.4f})")
            if genres != 'N/A':
                print(f"    Genres: {genres}")
        else:
            print(f"{i:2d}. Item {original_item_id:5d} (Similarity: {score:.4f})")


def main():
    print("=" * 80)
    print("RECOMMENDATION ENGINE - INTERACTIVE DEMO")
    print("=" * 80)

    # Load movies data
    print("\n[1/3] Loading movie data...")
    loader = MovieLensLoader(data_dir='data/raw')
    _, movies = loader.load_all(version='latest-small')
    print(f"Loaded {len(movies)} movies")

    # Load preprocessor
    print("\n[2/3] Loading preprocessor...")
    preprocessor_path = Path('models/saved_models/preprocessor.pkl')

    if not preprocessor_path.exists():
        print("ERROR: Preprocessor not found!")
        print("Please run 'python examples/train_models.py' first.")
        return

    with open(preprocessor_path, 'rb') as f:
        preprocessor = pickle.load(f)

    # Load model
    print("\n[3/3] Loading trained model...")
    models_dir = Path('models/saved_models')

    # Try to load ALS model (best performing)
    model_path = models_dir / 'als_model.pkl'

    if not model_path.exists():
        # Try to find any model
        model_files = list(models_dir.glob('*_model.pkl'))
        if not model_files:
            print("ERROR: No trained models found!")
            print("Please run 'python examples/train_models.py' first.")
            return
        model_path = model_files[0]

    model_data = ModelSaver.load_model(str(model_path))
    model = model_data['model']
    model_name = model_data['model_name']
    item_decoder = model_data['item_decoder']

    print(f"Using model: {model_name}")

    # Demo 1: User Recommendations
    print("\n" + "=" * 80)
    print("DEMO 1: PERSONALIZED RECOMMENDATIONS")
    print("=" * 80)

    # Get random users
    n_users = len(preprocessor.user_decoder)
    sample_users = np.random.choice(n_users, size=3, replace=False)

    for user_idx in sample_users:
        try:
            recommendations = model.recommend(user_idx, n=10)
            display_recommendations(user_idx, recommendations, movies, item_decoder)
        except Exception as e:
            print(f"Error getting recommendations for user {user_idx}: {e}")

    # Demo 2: Similar Items
    print("\n" + "=" * 80)
    print("DEMO 2: SIMILAR ITEMS")
    print("=" * 80)

    # Check if model supports similarity
    if hasattr(model, 'get_similar_items') or hasattr(model, 'similar_items'):
        # Get a popular movie
        popular_movies = [50, 100, 150]  # Some arbitrary item indices

        for item_idx in popular_movies:
            try:
                # Get original movie info
                original_item_id = item_decoder.get(item_idx, item_idx)
                movie_info = movies[movies['movieId'] == original_item_id]

                if not movie_info.empty:
                    title = movie_info.iloc[0]['title']
                    print(f"\nFinding movies similar to: {title}")

                    if hasattr(model, 'get_similar_items'):
                        similar = model.get_similar_items(item_idx, n=10)
                    else:
                        similar = model.similar_items(item_idx, n=10)

                    display_similar_items(item_idx, similar, movies, item_decoder)
                    break  # Just show one example

            except Exception as e:
                continue
    else:
        print(f"\nModel '{model_name}' does not support item similarity.")

    # Demo 3: Model Statistics
    print("\n" + "=" * 80)
    print("DEMO 3: MODEL INFORMATION")
    print("=" * 80)

    print(f"\nModel Name: {model_name}")
    print(f"Number of Users: {len(preprocessor.user_decoder)}")
    print(f"Number of Items: {len(preprocessor.item_decoder)}")

    if hasattr(model, 'get_user_embedding'):
        # Show embedding dimension
        sample_embedding = model.get_user_embedding(0)
        print(f"Embedding Dimension: {len(sample_embedding)}")

    metadata = model_data.get('metadata', {})
    if metadata:
        print(f"\nMetadata:")
        for key, value in metadata.items():
            print(f"  {key}: {value}")

    print("\n" + "=" * 80)
    print("DEMO COMPLETE!")
    print("=" * 80)

    print("\nNext steps:")
    print("  1. Start the API: python -m src.serving.api")
    print("  2. Make API requests:")
    print("     curl -X POST http://localhost:8000/recommend \\")
    print("       -H 'Content-Type: application/json' \\")
    print("       -d '{\"user_id\": 42, \"n\": 10}'")


if __name__ == "__main__":
    main()
