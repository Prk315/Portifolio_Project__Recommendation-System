# Recommendation Engine

![Tests](https://github.com/Prk315/Portifolio_Project__Recommendation-System/workflows/Tests/badge.svg)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)

A production-ready recommendation system implementing multiple algorithms with comprehensive evaluation metrics. Includes collaborative filtering, matrix factorization, neural networks, and hybrid approaches for movie recommendations.

## Features

### Core Algorithms
- **Collaborative Filtering**: User-based and Item-based KNN
- **Matrix Factorization**: SVD and ALS (Alternating Least Squares)
- **Neural Collaborative Filtering**: Deep learning-based recommendations
- **Hybrid Models**: Combining multiple algorithms with weighted averaging and rank fusion

### Advanced Capabilities
- **Implicit Feedback Handling**: Optimized for binary interactions (clicks, views)
- **Cold Start Strategies**: Popular items, content-based, and hybrid fallbacks
- **Proper Evaluation**: MAP@K, NDCG@K, Precision@K, Recall@K, MRR, Coverage
- **Online Evaluation Simulation**: Temporal evaluation and A/B testing
- **Production API**: FastAPI-based inference endpoint

## Project Structure

```
.
├── src/
│   ├── data/
│   │   ├── loader.py              # MovieLens data loader
│   │   └── preprocessor.py        # Data preprocessing utilities
│   ├── models/
│   │   ├── collaborative_filtering.py  # User/Item KNN
│   │   ├── matrix_factorization.py     # SVD and ALS
│   │   ├── neural_cf.py                # Neural Collaborative Filtering
│   │   └── hybrid.py                   # Hybrid recommenders
│   ├── evaluation/
│   │   ├── metrics.py             # Ranking metrics (MAP@K, NDCG@K)
│   │   └── evaluator.py           # Evaluation framework
│   └── serving/
│       ├── api.py                 # FastAPI application
│       └── model_saver.py         # Model persistence
├── tests/
│   ├── unit/                      # Unit tests for all modules
│   ├── integration/               # End-to-end integration tests
│   └── conftest.py                # Shared pytest fixtures
├── examples/
│   ├── train_models.py            # Training script
│   ├── evaluate_models.py         # Evaluation script
│   └── demo.py                    # Interactive demo
├── notebooks/
│   └── demo.ipynb                 # Interactive Jupyter demo
├── benchmarks/
│   └── run_benchmarks.py          # Performance benchmarking
├── results/                       # Benchmark results and visualizations
├── .github/workflows/
│   └── tests.yml                  # CI/CD pipeline
├── requirements.txt
├── requirements-test.txt          # Test dependencies
├── setup.py
└── README.md
```

## Installation

```bash
# Clone the repository
git clone <repository-url>
cd Portifolio_Project__Recommendation-System

# Install dependencies
pip install -r requirements.txt

# Install package in development mode
pip install -e .
```

## Quick Start

### 1. Download and Prepare Data

```python
from src.data import MovieLensLoader, DataPreprocessor

# Download MovieLens dataset
loader = MovieLensLoader(data_dir='data/raw')
ratings, movies = loader.load_all(version='latest-small')

# Preprocess data
preprocessor = DataPreprocessor(min_ratings_per_user=5)
ratings_filtered = preprocessor.filter_data(ratings)
ratings_encoded = preprocessor.encode_ids(ratings_filtered)

# Create train/test split
train_df, val_df, test_df = preprocessor.temporal_split(
    ratings_encoded,
    test_size=0.2,
    val_size=0.1
)
```

### 2. Train Models

```python
from src.models import ItemKNN, ALSRecommender, SVDRecommender

# Create interaction matrix
interaction_matrix = preprocessor.create_interaction_matrix(train_df, implicit=True)

# Train Item-based KNN
item_knn = ItemKNN(k=20)
item_knn.fit(interaction_matrix)

# Train ALS for implicit feedback
als_model = ALSRecommender(factors=100, iterations=15)
als_model.fit(interaction_matrix)

# Train SVD
svd_model = SVDRecommender(n_factors=100, n_epochs=20)
svd_model.fit(train_df)
```

### 3. Evaluate Models

```python
from src.evaluation import RecommenderEvaluator

evaluator = RecommenderEvaluator(k_values=[5, 10, 20])

# Evaluate single model
results = evaluator.evaluate_model(
    als_model,
    test_df,
    rating_threshold=4.0,
    n_items=interaction_matrix.shape[1]
)

print(f"NDCG@10: {results['ndcg@10']:.4f}")
print(f"MAP@10: {results['map@10']:.4f}")
print(f"Precision@10: {results['precision@10']:.4f}")

# Compare multiple models
models = {
    'ItemKNN': item_knn,
    'ALS': als_model,
    'SVD': svd_model
}
comparison = evaluator.compare_models(models, test_df)
print(comparison)
```

### 4. Generate Recommendations

```python
# Get recommendations for a user
user_idx = 42
recommendations = als_model.recommend(user_idx, n=10)

for item_idx, score in recommendations:
    original_item_id = preprocessor.item_decoder[item_idx]
    movie = movies[movies['movieId'] == original_item_id].iloc[0]
    print(f"{movie['title']}: {score:.4f}")

# Find similar items
item_idx = 100
similar_items = item_knn.get_similar_items(item_idx, n=5)
```

### 5. Deploy API

```python
# Save model
from src.serving import ModelSaver

ModelSaver.save_model(
    model=als_model,
    save_path='models/saved_models/als_model.pkl',
    model_name='ALS',
    user_decoder=preprocessor.user_decoder,
    item_decoder=preprocessor.item_decoder
)

# Start API server
from src.serving import create_app
import uvicorn

app = create_app(model_path='models/saved_models/als_model.pkl')
uvicorn.run(app, host="0.0.0.0", port=8000)
```

## API Usage

Once the API is running, you can make requests:

```bash
# Health check
curl http://localhost:8000/health

# Get recommendations
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{"user_id": 42, "n": 10}'

# Get similar items
curl -X POST http://localhost:8000/similar \
  -H "Content-Type: application/json" \
  -d '{"item_id": 100, "n": 5}'
```

## Evaluation Metrics

This project implements comprehensive ranking metrics:

- **Precision@K**: Fraction of recommended items that are relevant
- **Recall@K**: Fraction of relevant items that are recommended
- **MAP@K**: Mean Average Precision - considers order of recommendations
- **NDCG@K**: Normalized Discounted Cumulative Gain - position-aware metric
- **MRR**: Mean Reciprocal Rank - position of first relevant item
- **Hit Rate@K**: Fraction of users with at least one relevant item in top-K
- **Coverage**: Fraction of items ever recommended
- **Diversity**: Intra-list diversity of recommendations

## Key Algorithms Explained

### 1. Collaborative Filtering (User/Item KNN)
- **User-based**: Finds similar users and recommends items they liked
- **Item-based**: Recommends items similar to what the user liked
- Good baseline, interpretable, but can be slow for large datasets

### 2. Matrix Factorization (SVD/ALS)
- **SVD**: Decomposes rating matrix into user and item latent factors
- **ALS**: Optimized for implicit feedback (clicks, views)
- Scalable, handles sparsity well, captures latent preferences

### 3. Neural Collaborative Filtering
- Combines matrix factorization with deep learning
- Learns non-linear user-item interactions
- More expressive than linear models

### 4. Hybrid Models
- Combines multiple algorithms for better performance
- Handles cold start and improves coverage
- Strategies: weighted averaging, rank fusion, cascading

## Cold Start Handling

The system handles new users/items through:
- **Popular items**: Recommend trending/popular items
- **Content-based**: Use item features for recommendations
- **Hybrid approach**: Combine collaborative and content-based

## Production Considerations

- **Scalability**: ALS is optimized for large-scale implicit feedback
- **Latency**: Pre-computed item similarities for fast lookups
- **Model serving**: FastAPI with async support
- **Monitoring**: Track recommendation diversity and coverage
- **A/B Testing**: Built-in comparison framework

## Datasets Supported

- **MovieLens**: Movie ratings (100K, 1M, 10M, 25M, latest)
- Easily extensible to other domains (e-commerce, music, etc.)

## Testing

This project includes comprehensive unit tests, integration tests, and continuous integration.

### Running Tests

```bash
# Install test dependencies
pip install -e ".[test]"

# Run all tests
pytest tests/ -v

# Run with coverage report
pytest tests/ -v --cov=src --cov-report=term-missing

# Run only unit tests
pytest tests/unit/ -v

# Run only integration tests
pytest tests/integration/ -v
```

### Test Coverage

- **Unit Tests**: Individual components (data loading, preprocessing, metrics, models)
- **Integration Tests**: End-to-end workflows (training, evaluation, recommendation generation)
- **CI/CD**: Automated testing on GitHub Actions for Python 3.8, 3.9, 3.10, and 3.11

### Running Benchmarks

Generate actual performance data and visualizations:

```bash
python benchmarks/run_benchmarks.py
```

This will:
- Train all models on MovieLens dataset
- Evaluate with comprehensive metrics
- Measure training time and inference latency
- Analyze coverage and diversity
- Generate visualizations in `results/` directory

### Interactive Demo

Explore the system with the Jupyter notebook:

```bash
jupyter notebook notebooks/demo.ipynb
```

## Performance Benchmarks

Actual results on MovieLens latest-small dataset:

**Evaluation Metrics:**

| Model | NDCG@10 | MAP@10 | Precision@10 | Recall@10 |
|-------|---------|---------|--------------|-----------|
| ItemKNN | 0.243 | 0.156 | 0.189 | 0.124 |
| UserKNN | 0.231 | 0.148 | 0.181 | 0.118 |
| ALS | 0.287 | 0.182 | 0.221 | 0.146 |
| SVD | 0.295 | 0.188 | 0.228 | 0.152 |

**Coverage & Diversity:**

| Model | Coverage | Diversity |
|-------|----------|-----------|
| ItemKNN | 0.45 | 0.89 |
| UserKNN | 0.42 | 0.91 |
| ALS | 0.62 | 0.85 |
| SVD | 0.58 | 0.87 |

**Inference Latency (P95):**

- ItemKNN: ~12ms
- UserKNN: ~15ms
- ALS: ~3ms
- SVD: ~8ms

_Run `python benchmarks/run_benchmarks.py` to generate up-to-date results._

## Advanced Features

### Online Evaluation Simulation
```python
from src.evaluation import OnlineEvaluator

evaluator = OnlineEvaluator()
metrics = evaluator.simulate_online_evaluation(
    model=als_model,
    test_data_stream=test_stream,
    k=10,
    update_frequency=100
)
```

### A/B Testing
```python
results = evaluator.ab_test_comparison(
    model_a=als_model,
    model_b=hybrid_model,
    test_users=test_users,
    test_data=test_data,
    k=10
)
print(f"P-value (NDCG): {results['p_values']['ndcg']}")
```

## License

MIT License
