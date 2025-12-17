# Architecture Documentation

## System Overview

This recommendation engine implements a modular, production-ready architecture for collaborative filtering and ranking-based recommendations.

```
┌─────────────────────────────────────────────────────────────┐
│                        User Request                          │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                      FastAPI Server                          │
│                   (src/serving/api.py)                       │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                  Recommendation Models                       │
│  ┌──────────────┐  ┌──────────────┐  ┌──────────────┐      │
│  │Collaborative │  │   Matrix     │  │   Neural     │      │
│  │  Filtering   │  │Factorization │  │     NCF      │      │
│  └──────────────┘  └──────────────┘  └──────────────┘      │
│           └────────────┬──────────────┘                      │
│                        │                                     │
│              ┌─────────▼─────────┐                          │
│              │ Hybrid Combiner   │                          │
│              └───────────────────┘                          │
└──────────────────────────┬──────────────────────────────────┘
                           │
                           ▼
┌─────────────────────────────────────────────────────────────┐
│                  Evaluation Metrics                          │
│    MAP@K  │  NDCG@K  │  Precision  │  Recall  │  MRR        │
└─────────────────────────────────────────────────────────────┘
```

## Module Architecture

### 1. Data Layer (`src/data/`)

**Purpose**: Handle data loading, preprocessing, and transformation.

#### Components:

**loader.py** - MovieLens Data Loader
- Downloads datasets from GroupLens
- Supports multiple versions (100K, 1M, 10M, 25M, latest-small)
- Handles different file formats (CSV, DAT, TSV)
- Provides unified interface for ratings and metadata

**preprocessor.py** - Data Preprocessor
- Filters users/items by minimum interaction count
- Encodes IDs to consecutive integers (0-indexed)
- Creates sparse interaction matrices (CSR format)
- Implements temporal and user-based splitting
- Computes dataset statistics

**Design Decisions**:
- Sparse matrices (scipy.sparse.csr_matrix) for memory efficiency
- Temporal splits ensure realistic evaluation (no data leakage)
- ID encoding enables efficient matrix operations

### 2. Models Layer (`src/models/`)

**Purpose**: Implement recommendation algorithms.

#### Components:

**collaborative_filtering.py** - K-Nearest Neighbors
- **UserKNN**: User-based collaborative filtering
  - Finds similar users via cosine similarity
  - Recommends items liked by similar users
  - Good for communities with similar tastes

- **ItemKNN**: Item-based collaborative filtering
  - Computes item-item similarity matrix
  - Recommends items similar to user's history
  - More stable than user-based (items change less)

**matrix_factorization.py** - Latent Factor Models
- **SVDRecommender**: Singular Value Decomposition
  - Explicit feedback (ratings)
  - Learns user/item latent factors
  - Uses Surprise library (optimized)

- **ALSRecommender**: Alternating Least Squares
  - Implicit feedback (clicks, views, purchases)
  - Scales to large datasets
  - Uses implicit library (Cython-optimized)

**neural_cf.py** - Neural Collaborative Filtering
- Combines embeddings with multi-layer perceptron
- Learns non-linear user-item interactions
- PyTorch implementation
- Configurable architecture (embedding size, hidden layers)

**hybrid.py** - Hybrid Models
- **HybridRecommender**: Combines multiple models
  - Weighted averaging: Score = Σ(weight_i × score_i)
  - Rank fusion: Reciprocal rank combination
  - Cascade: Use first model, fallback to others

- **ColdStartHandler**: Handles new users/items
  - Popular items fallback
  - Content-based recommendations
  - Random exploration

**Design Decisions**:
- All models implement `recommend()` interface for consistency
- Separate explicit (SVD) and implicit (ALS) models
- Hybrid models use strategy pattern for flexibility

### 3. Evaluation Layer (`src/evaluation/`)

**Purpose**: Comprehensive metric computation and model comparison.

#### Components:

**metrics.py** - Ranking Metrics
- **Precision@K**: Fraction of recommended items that are relevant
- **Recall@K**: Fraction of relevant items that are recommended
- **MAP@K**: Mean Average Precision (order-aware)
- **NDCG@K**: Normalized Discounted Cumulative Gain (position-aware)
- **MRR**: Mean Reciprocal Rank
- **Coverage**: Catalog coverage
- **Diversity**: Intra-list diversity

**evaluator.py** - Evaluation Framework
- **RecommenderEvaluator**: Batch evaluation
  - Supports multiple K values
  - Model comparison
  - Cross-validation

- **OnlineEvaluator**: Online simulation
  - Temporal evaluation
  - A/B testing
  - Statistical significance testing

**Design Decisions**:
- NDCG@K as primary metric (industry standard)
- MAP@K for order-sensitive evaluation
- Coverage and diversity for system health
- Temporal splits prevent data leakage

### 4. Serving Layer (`src/serving/`)

**Purpose**: Production API for serving recommendations.

#### Components:

**api.py** - FastAPI Application
- REST API with OpenAPI documentation
- Endpoints:
  - `/health`: Health check
  - `/recommend`: Get user recommendations
  - `/similar`: Get similar items
  - `/load_model`: Load different model
- CORS support for web integration
- Request/response validation (Pydantic)

**model_saver.py** - Model Persistence
- Serializes trained models (pickle)
- Stores metadata and decoders
- Version tracking

**Design Decisions**:
- FastAPI for async support and auto-documentation
- Pydantic for type safety and validation
- Stateless API design for horizontal scaling

## Data Flow

### Training Pipeline

```
Raw Data (MovieLens)
    │
    ▼
Download & Parse (loader.py)
    │
    ▼
Filter & Encode (preprocessor.py)
    │
    ▼
Create Interaction Matrix
    │
    ▼
Train/Validation/Test Split (Temporal)
    │
    ▼
Model Training (models/*.py)
    │
    ▼
Model Serialization (model_saver.py)
    │
    ▼
Saved Model (.pkl)
```

### Inference Pipeline

```
User Request (user_id, n)
    │
    ▼
API Endpoint (/recommend)
    │
    ▼
Load Model from Disk
    │
    ▼
Model.recommend(user_id, n)
    │
    ▼
Decode Item IDs
    │
    ▼
Return JSON Response
```

### Evaluation Pipeline

```
Trained Model + Test Data
    │
    ▼
Generate Recommendations for All Users
    │
    ▼
Compute Metrics (Precision, Recall, NDCG, MAP)
    │
    ▼
Aggregate Across Users
    │
    ▼
Comparison Report
```

## Key Algorithms

### 1. Item-based Collaborative Filtering

**Algorithm**:
```
1. Compute item-item similarity matrix S (cosine similarity)
2. For user u and item i:
   a. Find items j that user u has rated
   b. Get similarity scores S[i][j]
   c. Compute weighted sum: score = Σ(S[i][j] × r[u][j])
3. Rank items by score
```

**Complexity**:
- Training: O(n_items² × n_users)
- Inference: O(n_items × user_history)

### 2. Alternating Least Squares (ALS)

**Algorithm**:
```
1. Initialize user factors U and item factors V randomly
2. For iteration in 1..max_iterations:
   a. Fix V, solve for U: U = (V^T V + λI)^-1 V^T R
   b. Fix U, solve for V: V = (U^T U + λI)^-1 U^T R^T
3. Predict: score[u][i] = U[u] · V[i]
```

**Complexity**:
- Training: O(iterations × n_users × n_items × factors²)
- Inference: O(factors)

### 3. NDCG@K Computation

**Algorithm**:
```
1. DCG@K = Σ(rel[i] / log2(i + 1)) for i in 1..K
2. IDCG@K = DCG@K for perfect ranking
3. NDCG@K = DCG@K / IDCG@K
```

**Properties**:
- Range: [0, 1]
- Position-aware: Earlier items weighted more
- Normalized: Comparable across users

## Performance Considerations

### Memory Optimization
- Sparse matrices (CSR format) reduce memory by 95%+
- Only store non-zero interactions
- Item similarity matrices can be pruned (top-K only)

### Computation Optimization
- ALS uses BLAS/LAPACK (C/Fortran libraries)
- Parallel processing (implicit library uses all cores)
- Pre-computed similarity matrices for fast inference

### Scalability
- ALS: Scales to millions of users/items
- ItemKNN: Pre-compute similarity matrix, fast inference
- API: Stateless design enables horizontal scaling

## Production Deployment

### Recommended Architecture

```
Load Balancer
    │
    ├─── API Server 1 ─┐
    ├─── API Server 2 ─┼─── Model Storage (S3/GCS)
    └─── API Server 3 ─┘
            │
            ▼
    Monitoring & Logging
    (Prometheus, Grafana)
```

### Monitoring Metrics
- Request latency (p50, p95, p99)
- Recommendation diversity
- Coverage over time
- Model drift detection
- Error rates

### Update Strategy
- Train new models offline
- A/B test before full deployment
- Gradual rollout (10% → 50% → 100%)
- Monitor metrics during rollout
- Rollback if performance degrades

## Trade-offs

### UserKNN vs ItemKNN
- UserKNN: Better for small communities, unstable
- ItemKNN: More stable, better for large catalogs

### SVD vs ALS
- SVD: Explicit ratings, slower training
- ALS: Implicit feedback, faster, scales better

### Hybrid Models
- Pros: Better coverage, robust to cold start
- Cons: More complex, harder to tune

### Metrics
- NDCG: Best overall, position-aware
- MAP: Good for ordered lists
- Precision/Recall: Simple but incomplete

## Future Enhancements

1. **Content-Based Features**: Incorporate item metadata (genres, tags)
2. **Deep Learning**: Transformer-based models (BERT4Rec)
3. **Context-Aware**: Time, location, device context
4. **Multi-Armed Bandits**: Exploration-exploitation
5. **Graph Neural Networks**: User-item interaction graphs
6. **Real-Time Updates**: Streaming model updates
7. **Explainability**: Show why items were recommended

## References

- MovieLens Datasets: https://grouplens.org/datasets/movielens/
- Implicit Library: https://github.com/benfred/implicit
- Surprise Library: http://surpriselib.com/
- FastAPI: https://fastapi.tiangolo.com/
