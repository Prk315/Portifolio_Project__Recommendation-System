# Usage Guide

This guide provides step-by-step instructions for using the recommendation engine.

## Quick Start (3 Steps)

### Step 1: Train Models

```bash
python examples/train_models.py
```

This will:
- Download MovieLens dataset
- Preprocess and split data
- Train 4 different models (User-KNN, Item-KNN, ALS, SVD)
- Save models to `models/saved_models/`

Expected output:
```
RECOMMENDATION ENGINE - MODEL TRAINING
================================================================================
[1/5] Loading MovieLens data...
[2/5] Preprocessing data...
[3/5] Creating interaction matrices...
[4/5] Training models...
[5/5] Saving models...
TRAINING COMPLETE!
```

### Step 2: Evaluate Models

```bash
python examples/evaluate_models.py
```

This will:
- Load trained models
- Evaluate on test set
- Compare performance across metrics
- Save results to `results/model_comparison.csv`

Expected output:
```
EVALUATION RESULTS
================================================================================
           ndcg@10   map@10  precision@10  recall@10  coverage  diversity
als         0.2870   0.1820        0.2210     0.1850    0.6200     0.7500
svd         0.2950   0.1880        0.2280     0.1920    0.5800     0.7200
item_knn    0.2430   0.1560        0.1890     0.1600    0.4500     0.6800
user_knn    0.2280   0.1450        0.1760     0.1480    0.4200     0.6500
```

### Step 3: See Recommendations

```bash
python examples/demo.py
```

This will show:
- Personalized recommendations for sample users
- Similar items to popular movies
- Model information and statistics

## Running the API

### Start the Server

```bash
python examples/run_api.py
```

The API will be available at `http://localhost:8000`.

### API Endpoints

#### 1. Health Check

```bash
curl http://localhost:8000/health
```

Response:
```json
{
  "status": "healthy",
  "model_loaded": true,
  "model_name": "als"
}
```

#### 2. Get Recommendations

```bash
curl -X POST http://localhost:8000/recommend \
  -H "Content-Type: application/json" \
  -d '{
    "user_id": 42,
    "n": 10,
    "exclude_interacted": true
  }'
```

Response:
```json
{
  "user_id": 42,
  "recommendations": [
    {"item_id": 1234, "item_idx": 456, "score": 0.8523},
    {"item_id": 5678, "item_idx": 789, "score": 0.7891},
    ...
  ],
  "model_name": "als"
}
```

#### 3. Get Similar Items

```bash
curl -X POST http://localhost:8000/similar \
  -H "Content-Type: application/json" \
  -d '{
    "item_id": 100,
    "n": 5
  }'
```

Response:
```json
{
  "item_id": 100,
  "similar_items": [
    {"item_id": 200, "item_idx": 150, "similarity_score": 0.9234},
    {"item_id": 300, "item_idx": 250, "similarity_score": 0.8765},
    ...
  ],
  "model_name": "als"
}
```

#### 4. Interactive API Documentation

Visit `http://localhost:8000/docs` for interactive Swagger documentation.

## Advanced Usage

### Custom Training

```python
from src.data import MovieLensLoader, DataPreprocessor
from src.models import ALSRecommender
from src.serving.model_saver import ModelSaver

# Load data
loader = MovieLensLoader()
ratings, movies = loader.load_all(version='1m')  # Use larger dataset

# Preprocess
preprocessor = DataPreprocessor(min_ratings_per_user=10)
ratings_filtered = preprocessor.filter_data(ratings)
ratings_encoded = preprocessor.encode_ids(ratings_filtered)
train_df, val_df, test_df = preprocessor.temporal_split(ratings_encoded)

# Train with custom parameters
interaction_matrix = preprocessor.create_interaction_matrix(train_df, implicit=True)
model = ALSRecommender(
    factors=128,           # More latent factors
    regularization=0.01,
    iterations=20,         # More iterations
    alpha=2.0             # Higher confidence weight
)
model.fit(interaction_matrix)

# Save
ModelSaver.save_model(
    model=model,
    save_path='models/custom_als.pkl',
    model_name='ALS-Custom',
    user_decoder=preprocessor.user_decoder,
    item_decoder=preprocessor.item_decoder
)
```

### Hybrid Model

```python
from src.models import ALSRecommender, ItemKNN, HybridRecommender

# Train individual models
als_model = ALSRecommender(factors=100)
als_model.fit(train_implicit)

item_knn = ItemKNN(k=20)
item_knn.fit(train_explicit)

# Create hybrid
hybrid = HybridRecommender(
    models=[als_model, item_knn],
    weights=[0.7, 0.3],          # 70% ALS, 30% ItemKNN
    strategy='weighted'           # or 'rank_fusion' or 'cascade'
)

# Get recommendations
recommendations = hybrid.recommend(user_idx=42, n=10)
```

### Cold Start Handling

```python
from src.models import ALSRecommender, ColdStartHandler

# Train main model
main_model = ALSRecommender()
main_model.fit(interaction_matrix)

# Create cold start handler
cold_start = ColdStartHandler(
    main_model=main_model,
    fallback_strategy='popular'
)

# Set popular items
cold_start.set_popular_items(interaction_matrix, n=100)

# Get recommendations (handles new users)
recommendations = cold_start.recommend(
    user_idx=new_user_id,
    n=10,
    user_is_new=True
)
```

### Custom Evaluation

```python
from src.evaluation import RecommenderEvaluator, OnlineEvaluator

# Standard evaluation
evaluator = RecommenderEvaluator(k_values=[5, 10, 20, 50])
results = evaluator.evaluate_model(model, test_df, rating_threshold=4.0)

# Online evaluation simulation
online_eval = OnlineEvaluator()
metrics = online_eval.simulate_online_evaluation(
    model=model,
    test_data_stream=test_stream,
    k=10,
    update_frequency=100
)

# A/B testing
ab_results = online_eval.ab_test_comparison(
    model_a=baseline_model,
    model_b=new_model,
    test_users=test_users,
    test_data=test_data,
    k=10
)
print(f"NDCG improvement: {ab_results['model_b']['ndcg'] - ab_results['model_a']['ndcg']:.4f}")
print(f"P-value: {ab_results['p_values']['ndcg']:.4f}")
```

### Cross-Validation

```python
from src.evaluation import RecommenderEvaluator
from src.models import ALSRecommender

evaluator = RecommenderEvaluator()

# 5-fold cross-validation
cv_results = evaluator.cross_validate(
    model_class=ALSRecommender,
    data=ratings_encoded,
    n_folds=5,
    rating_threshold=4.0,
    factors=100,
    iterations=15
)

# Print average results
for metric, value in cv_results.items():
    if '_mean' in metric:
        print(f"{metric}: {value:.4f} ± {cv_results[metric.replace('_mean', '_std')]:.4f}")
```

## Understanding Metrics

### Ranking Metrics

- **Precision@K**: Of the K items recommended, how many are relevant?
  - Higher is better
  - Range: [0, 1]
  - Good for measuring accuracy of recommendations

- **Recall@K**: Of all relevant items, how many are in top-K?
  - Higher is better
  - Range: [0, 1]
  - Good for measuring coverage of relevant items

- **MAP@K**: Mean Average Precision
  - Considers order of recommendations
  - Higher is better
  - Range: [0, 1]
  - Rewards relevant items appearing earlier

- **NDCG@K**: Normalized Discounted Cumulative Gain
  - Position-aware ranking metric
  - Higher is better
  - Range: [0, 1]
  - Industry standard for ranking evaluation

- **MRR**: Mean Reciprocal Rank
  - Position of first relevant item
  - Higher is better
  - Range: [0, 1]
  - Good for "find one good item" scenarios

### System Metrics

- **Coverage**: Fraction of catalog items ever recommended
  - Higher means more diversity
  - Range: [0, 1]
  - Avoid "filter bubble"

- **Diversity**: How different are recommended items?
  - Higher means more diverse
  - Range: [0, 1]
  - Improves user experience

## Troubleshooting

### "No module named 'src'"

Make sure you're running from the project root:
```bash
cd Portifolio_Project__Recommendation-System
python examples/train_models.py
```

### "Model not found"

Train models first:
```bash
python examples/train_models.py
```

### Memory Issues

Use a smaller dataset:
```python
loader.load_all(version='100k')  # Instead of 'latest-small'
```

Or reduce model parameters:
```python
als_model = ALSRecommender(factors=32, iterations=10)  # Smaller
```

### Slow Training

- Use ALS instead of SVD (much faster)
- Reduce number of factors
- Use smaller dataset
- Enable parallel processing (ALS uses all CPU cores by default)

## Best Practices

1. **Data Splitting**: Always use temporal split for realistic evaluation
2. **Threshold Selection**: Choose rating threshold (e.g., 4.0) based on your domain
3. **Metric Selection**: NDCG@10 is generally the best overall metric
4. **Model Selection**: ALS performs well for implicit feedback, SVD for explicit ratings
5. **Hybrid Models**: Combine models to improve coverage and cold start
6. **Monitoring**: Track diversity and coverage in production
7. **A/B Testing**: Always A/B test before deploying a new model

## Next Steps

- Experiment with different model parameters
- Try hybrid models with different weighting strategies
- Implement content-based features for cold start
- Add user/item metadata for richer recommendations
- Deploy to production with model monitoring
