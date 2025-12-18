"""
Benchmark script to generate actual performance data.

This script:
1. Loads MovieLens data
2. Trains multiple models
3. Evaluates them on test set
4. Generates performance reports
"""
import sys
import time
import json
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.data.loader import MovieLensLoader
from src.data.preprocessor import DataPreprocessor
from src.models.collaborative_filtering import ItemKNN, UserKNN
from src.models.matrix_factorization import ALSRecommender, SVDRecommender
from src.evaluation.evaluator import RecommenderEvaluator
from src.evaluation.metrics import RankingMetrics


def load_and_prepare_data(version='latest-small'):
    """Load and prepare MovieLens data."""
    print("="*80)
    print("Loading and Preparing Data")
    print("="*80)

    loader = MovieLensLoader(data_dir='data/raw')
    ratings, movies = loader.load_all(version=version)

    print(f"Loaded {len(ratings):,} ratings")
    print(f"Users: {ratings['userId'].nunique():,}")
    print(f"Movies: {ratings['movieId'].nunique():,}")

    # Preprocess
    preprocessor = DataPreprocessor(min_ratings_per_user=5, min_ratings_per_item=5)
    ratings_filtered = preprocessor.filter_data(ratings)
    ratings_encoded = preprocessor.encode_ids(ratings_filtered)

    # Split
    train_df, val_df, test_df = preprocessor.temporal_split(
        ratings_encoded, test_size=0.2, val_size=0.1
    )

    # Create interaction matrix
    interaction_matrix = preprocessor.create_interaction_matrix(train_df, implicit=True)

    return {
        'preprocessor': preprocessor,
        'train_df': train_df,
        'val_df': val_df,
        'test_df': test_df,
        'interaction_matrix': interaction_matrix,
        'movies': movies
    }


def train_models(interaction_matrix, train_df):
    """Train all models and measure training time."""
    print("\n" + "="*80)
    print("Training Models")
    print("="*80)

    models = {}
    training_times = {}

    # ItemKNN
    print("\nTraining ItemKNN...")
    start = time.time()
    item_knn = ItemKNN(k=20, similarity='cosine')
    item_knn.fit(interaction_matrix)
    training_times['ItemKNN'] = time.time() - start
    models['ItemKNN'] = item_knn
    print(f"✓ ItemKNN trained in {training_times['ItemKNN']:.2f}s")

    # UserKNN
    print("\nTraining UserKNN...")
    start = time.time()
    user_knn = UserKNN(k=20, similarity='cosine')
    user_knn.fit(interaction_matrix)
    training_times['UserKNN'] = time.time() - start
    models['UserKNN'] = user_knn
    print(f"✓ UserKNN trained in {training_times['UserKNN']:.2f}s")

    # ALS
    print("\nTraining ALS...")
    start = time.time()
    als_model = ALSRecommender(factors=100, iterations=15)
    als_model.fit(interaction_matrix)
    training_times['ALS'] = time.time() - start
    models['ALS'] = als_model
    print(f"✓ ALS trained in {training_times['ALS']:.2f}s")

    # SVD
    print("\nTraining SVD...")
    start = time.time()
    svd_model = SVDRecommender(n_factors=100, n_epochs=20)
    svd_model.fit(train_df)
    training_times['SVD'] = time.time() - start
    models['SVD'] = svd_model
    print(f"✓ SVD trained in {training_times['SVD']:.2f}s")

    return models, training_times


def evaluate_models(models, test_df, n_items):
    """Evaluate all models."""
    print("\n" + "="*80)
    print("Evaluating Models")
    print("="*80)

    evaluator = RecommenderEvaluator(k_values=[5, 10, 20])

    comparison = evaluator.compare_models(
        models,
        test_df,
        rating_threshold=4.0,
        n_items=n_items
    )

    print("\nEvaluation Results:")
    print(comparison.to_string())

    return comparison


def measure_inference_latency(models, interaction_matrix, n_samples=100):
    """Measure inference latency."""
    print("\n" + "="*80)
    print("Measuring Inference Latency")
    print("="*80)

    import numpy as np

    latencies = {}

    for model_name, model in models.items():
        times = []

        # Sample users
        sample_users = np.random.randint(0, interaction_matrix.shape[0], n_samples)

        for user_idx in sample_users:
            start = time.time()
            try:
                _ = model.recommend(user_idx, n=10)
                times.append(time.time() - start)
            except:
                continue

        if times:
            latencies[model_name] = {
                'mean_ms': np.mean(times) * 1000,
                'p50_ms': np.percentile(times, 50) * 1000,
                'p95_ms': np.percentile(times, 95) * 1000,
                'p99_ms': np.percentile(times, 99) * 1000
            }

            print(f"\n{model_name}:")
            print(f"  Mean: {latencies[model_name]['mean_ms']:.2f}ms")
            print(f"  P50:  {latencies[model_name]['p50_ms']:.2f}ms")
            print(f"  P95:  {latencies[model_name]['p95_ms']:.2f}ms")
            print(f"  P99:  {latencies[model_name]['p99_ms']:.2f}ms")

    return latencies


def analyze_coverage_diversity(models, test_df, n_items, n_samples=200):
    """Analyze coverage and diversity."""
    print("\n" + "="*80)
    print("Analyzing Coverage and Diversity")
    print("="*80)

    results = {}

    test_users = test_df['user_idx'].unique()[:n_samples]

    for model_name, model in models.items():
        all_recs = []

        for user_idx in test_users:
            try:
                recs = model.recommend(user_idx, n=10)
                all_recs.append([item for item, _ in recs])
            except:
                continue

        if all_recs:
            coverage = RankingMetrics.coverage(all_recs, n_items)
            diversity = RankingMetrics.diversity(all_recs)

            results[model_name] = {
                'coverage': coverage,
                'diversity': diversity
            }

            print(f"\n{model_name}:")
            print(f"  Coverage:  {coverage:.4f}")
            print(f"  Diversity: {diversity:.4f}")

    return results


def generate_visualizations(comparison, training_times, latencies, coverage_diversity):
    """Generate visualization plots."""
    print("\n" + "="*80)
    print("Generating Visualizations")
    print("="*80)

    sns.set_style('whitegrid')

    # 1. Model Comparison Plot
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    metrics = ['ndcg@10', 'map@10', 'precision@10', 'recall@10']

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        comparison[metric].plot(kind='bar', ax=ax, color='steelblue')
        ax.set_title(metric.upper(), fontsize=14, fontweight='bold')
        ax.set_xlabel('Model')
        ax.set_ylabel('Score')
        ax.set_ylim([0, max(comparison[metric]) * 1.2])
        ax.grid(axis='y', alpha=0.3)

        for i, v in enumerate(comparison[metric]):
            ax.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig('results/model_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ Saved results/model_comparison.png")

    # 2. Training Time Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    models_list = list(training_times.keys())
    times = [training_times[m] for m in models_list]

    ax.bar(models_list, times, color='coral')
    ax.set_title('Training Time Comparison', fontsize=14, fontweight='bold')
    ax.set_xlabel('Model')
    ax.set_ylabel('Time (seconds)')
    ax.grid(axis='y', alpha=0.3)

    for i, v in enumerate(times):
        ax.text(i, v + 0.5, f'{v:.2f}s', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig('results/training_times.png', dpi=150, bbox_inches='tight')
    print("✓ Saved results/training_times.png")

    # 3. Latency Comparison
    fig, ax = plt.subplots(figsize=(10, 6))
    models_list = list(latencies.keys())
    mean_latencies = [latencies[m]['mean_ms'] for m in models_list]
    p95_latencies = [latencies[m]['p95_ms'] for m in models_list]

    x = range(len(models_list))
    width = 0.35

    ax.bar([i - width/2 for i in x], mean_latencies, width, label='Mean', color='skyblue')
    ax.bar([i + width/2 for i in x], p95_latencies, width, label='P95', color='lightcoral')

    ax.set_title('Inference Latency Comparison', fontsize=14, fontweight='bold')
    ax.set_xlabel('Model')
    ax.set_ylabel('Latency (ms)')
    ax.set_xticks(x)
    ax.set_xticklabels(models_list)
    ax.legend()
    ax.grid(axis='y', alpha=0.3)

    plt.tight_layout()
    plt.savefig('results/latency_comparison.png', dpi=150, bbox_inches='tight')
    print("✓ Saved results/latency_comparison.png")

    # 4. Coverage & Diversity
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 6))

    models_list = list(coverage_diversity.keys())
    coverages = [coverage_diversity[m]['coverage'] for m in models_list]
    diversities = [coverage_diversity[m]['diversity'] for m in models_list]

    ax1.bar(models_list, coverages, color='mediumseagreen')
    ax1.set_title('Catalog Coverage', fontsize=14, fontweight='bold')
    ax1.set_ylabel('Coverage')
    ax1.grid(axis='y', alpha=0.3)

    for i, v in enumerate(coverages):
        ax1.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

    ax2.bar(models_list, diversities, color='mediumpurple')
    ax2.set_title('Recommendation Diversity', fontsize=14, fontweight='bold')
    ax2.set_ylabel('Diversity')
    ax2.grid(axis='y', alpha=0.3)

    for i, v in enumerate(diversities):
        ax2.text(i, v + 0.01, f'{v:.3f}', ha='center', va='bottom')

    plt.tight_layout()
    plt.savefig('results/coverage_diversity.png', dpi=150, bbox_inches='tight')
    print("✓ Saved results/coverage_diversity.png")


def save_results(comparison, training_times, latencies, coverage_diversity):
    """Save results to JSON and CSV."""
    print("\n" + "="*80)
    print("Saving Results")
    print("="*80)

    # Save comparison to CSV
    comparison.to_csv('results/benchmark_results.csv')
    print("✓ Saved results/benchmark_results.csv")

    # Save all metrics to JSON
    results = {
        'evaluation_metrics': comparison.to_dict(),
        'training_times': training_times,
        'latencies': latencies,
        'coverage_diversity': coverage_diversity
    }

    with open('results/benchmark_results.json', 'w') as f:
        json.dump(results, f, indent=2)
    print("✓ Saved results/benchmark_results.json")


def main():
    """Run complete benchmark suite."""
    print("\n" + "="*80)
    print("RECOMMENDATION SYSTEM BENCHMARKS")
    print("="*80)

    # Load data
    data = load_and_prepare_data()

    # Train models
    models, training_times = train_models(
        data['interaction_matrix'],
        data['train_df']
    )

    # Evaluate models
    comparison = evaluate_models(
        models,
        data['test_df'],
        data['interaction_matrix'].shape[1]
    )

    # Measure latency
    latencies = measure_inference_latency(
        models,
        data['interaction_matrix']
    )

    # Analyze coverage & diversity
    coverage_diversity = analyze_coverage_diversity(
        models,
        data['test_df'],
        data['interaction_matrix'].shape[1]
    )

    # Generate visualizations
    generate_visualizations(
        comparison,
        training_times,
        latencies,
        coverage_diversity
    )

    # Save results
    save_results(
        comparison,
        training_times,
        latencies,
        coverage_diversity
    )

    print("\n" + "="*80)
    print("✓ BENCHMARKS COMPLETE!")
    print("="*80)
    print("\nResults saved to:")
    print("  - results/benchmark_results.csv")
    print("  - results/benchmark_results.json")
    print("  - results/model_comparison.png")
    print("  - results/training_times.png")
    print("  - results/latency_comparison.png")
    print("  - results/coverage_diversity.png")


if __name__ == '__main__':
    main()
