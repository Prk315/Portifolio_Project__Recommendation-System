"""
Evaluation script for recommendation models.
Compares multiple models using comprehensive ranking metrics.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import pickle
import pandas as pd
from src.data import MovieLensLoader, DataPreprocessor
from src.evaluation import RecommenderEvaluator
from src.serving.model_saver import ModelSaver
import warnings
warnings.filterwarnings('ignore')


def main():
    print("=" * 80)
    print("RECOMMENDATION ENGINE - MODEL EVALUATION")
    print("=" * 80)

    # 1. Load data
    print("\n[1/4] Loading data...")
    loader = MovieLensLoader(data_dir='data/raw')
    ratings, movies = loader.load_all(version='latest-small')

    # 2. Preprocess
    print("[2/4] Preprocessing...")
    preprocessor = DataPreprocessor(min_ratings_per_user=5, min_ratings_per_item=5)
    ratings_filtered = preprocessor.filter_data(ratings)
    ratings_encoded = preprocessor.encode_ids(ratings_filtered)
    train_df, val_df, test_df = preprocessor.temporal_split(ratings_encoded, test_size=0.2, val_size=0.1)

    n_items = ratings_encoded['item_idx'].max() + 1

    # 3. Load models
    print("\n[3/4] Loading trained models...")
    models_dir = Path('models/saved_models')

    if not models_dir.exists():
        print("ERROR: No trained models found!")
        print("Please run 'python examples/train_models.py' first.")
        return

    models = {}
    for model_file in models_dir.glob('*_model.pkl'):
        model_data = ModelSaver.load_model(str(model_file))
        model_name = model_data['model_name']
        models[model_name] = model_data['model']
        print(f"  Loaded: {model_name}")

    if not models:
        print("ERROR: No models found in models/saved_models/")
        return

    # 4. Evaluate
    print("\n[4/4] Evaluating models...")
    print("\nThis may take a few minutes...\n")

    evaluator = RecommenderEvaluator(k_values=[5, 10, 20])

    # Compare all models
    comparison = evaluator.compare_models(
        models=models,
        test_data=test_df,
        rating_threshold=4.0
    )

    # Display results
    print("\n" + "=" * 80)
    print("EVALUATION RESULTS")
    print("=" * 80)

    # Format for display
    pd.set_option('display.max_columns', None)
    pd.set_option('display.width', 120)
    pd.set_option('display.float_format', '{:.4f}'.format)

    print("\nFull Comparison:")
    print(comparison)

    # Highlight best model for each metric
    print("\n\nBest Models by Metric:")
    print("-" * 80)

    key_metrics = ['ndcg@10', 'map@10', 'precision@10', 'recall@10', 'coverage', 'diversity']

    for metric in key_metrics:
        if metric in comparison.columns:
            best_model = comparison[metric].idxmax()
            best_score = comparison[metric].max()
            print(f"{metric:15s}: {best_model:10s} ({best_score:.4f})")

    # Detailed results for best model
    print("\n\nDetailed Results (Best Model by NDCG@10):")
    print("-" * 80)

    if 'ndcg@10' in comparison.columns:
        best_model_name = comparison['ndcg@10'].idxmax()
        best_model_results = comparison.loc[best_model_name]

        print(f"\nModel: {best_model_name}")
        print("\nRanking Metrics:")
        for k in [5, 10, 20]:
            print(f"  @{k}:")
            if f'precision@{k}' in best_model_results:
                print(f"    Precision: {best_model_results[f'precision@{k}']:.4f}")
            if f'recall@{k}' in best_model_results:
                print(f"    Recall:    {best_model_results[f'recall@{k}']:.4f}")
            if f'ndcg@{k}' in best_model_results:
                print(f"    NDCG:      {best_model_results[f'ndcg@{k}']:.4f}")
            if f'map@{k}' in best_model_results:
                print(f"    MAP:       {best_model_results[f'map@{k}']:.4f}")

        print("\nOther Metrics:")
        if 'mrr' in best_model_results:
            print(f"  MRR:       {best_model_results['mrr']:.4f}")
        if 'coverage' in best_model_results:
            print(f"  Coverage:  {best_model_results['coverage']:.4f}")
        if 'diversity' in best_model_results:
            print(f"  Diversity: {best_model_results['diversity']:.4f}")

    # Save results
    results_dir = Path('results')
    results_dir.mkdir(exist_ok=True)
    comparison.to_csv(results_dir / 'model_comparison.csv')
    print(f"\n\nResults saved to: {results_dir / 'model_comparison.csv'}")

    print("\n" + "=" * 80)
    print("EVALUATION COMPLETE!")
    print("=" * 80)


if __name__ == "__main__":
    main()
