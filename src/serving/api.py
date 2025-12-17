from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field
from typing import List, Optional, Dict
import pickle
import numpy as np
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class RecommendationRequest(BaseModel):
    """Request model for recommendations."""
    user_id: int = Field(..., description="User ID")
    n: int = Field(10, description="Number of recommendations", ge=1, le=100)
    exclude_interacted: bool = Field(True, description="Exclude already interacted items")


class RecommendationResponse(BaseModel):
    """Response model for recommendations."""
    user_id: int
    recommendations: List[Dict[str, any]]
    model_name: str


class SimilarItemsRequest(BaseModel):
    """Request model for similar items."""
    item_id: int = Field(..., description="Item ID")
    n: int = Field(10, description="Number of similar items", ge=1, le=100)


class SimilarItemsResponse(BaseModel):
    """Response model for similar items."""
    item_id: int
    similar_items: List[Dict[str, any]]
    model_name: str


class HealthResponse(BaseModel):
    """Health check response."""
    status: str
    model_loaded: bool
    model_name: Optional[str]


class RecommenderService:
    """Service for loading and serving recommendations."""

    def __init__(self, model_path: Optional[str] = None):
        """
        Initialize the recommender service.

        Args:
            model_path: Path to saved model file
        """
        self.model = None
        self.model_name = None
        self.item_decoder = {}
        self.user_decoder = {}

        if model_path:
            self.load_model(model_path)

    def load_model(self, model_path: str):
        """Load a trained model."""
        path = Path(model_path)

        if not path.exists():
            raise FileNotFoundError(f"Model not found at {model_path}")

        with open(path, 'rb') as f:
            model_data = pickle.load(f)

        self.model = model_data['model']
        self.model_name = model_data.get('model_name', 'unknown')
        self.item_decoder = model_data.get('item_decoder', {})
        self.user_decoder = model_data.get('user_decoder', {})

        print(f"Model loaded: {self.model_name}")

    def get_recommendations(
        self,
        user_id: int,
        n: int = 10,
        exclude_interacted: bool = True
    ) -> List[Dict]:
        """
        Get recommendations for a user.

        Args:
            user_id: User ID
            n: Number of recommendations
            exclude_interacted: Exclude already interacted items

        Returns:
            List of recommendation dictionaries
        """
        if self.model is None:
            raise ValueError("No model loaded")

        try:
            # Get recommendations
            recs = self.model.recommend(user_id, n=n, exclude_interacted=exclude_interacted)

            # Format response
            recommendations = []
            for item_idx, score in recs:
                # Decode item ID if decoder available
                original_item_id = self.item_decoder.get(item_idx, item_idx)

                recommendations.append({
                    'item_id': original_item_id,
                    'item_idx': item_idx,
                    'score': float(score)
                })

            return recommendations

        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Recommendation failed: {str(e)}")

    def get_similar_items(self, item_id: int, n: int = 10) -> List[Dict]:
        """
        Get items similar to a given item.

        Args:
            item_id: Item ID
            n: Number of similar items

        Returns:
            List of similar item dictionaries
        """
        if self.model is None:
            raise ValueError("No model loaded")

        # Check if model supports similarity
        if not hasattr(self.model, 'get_similar_items') and not hasattr(self.model, 'similar_items'):
            raise HTTPException(
                status_code=400,
                detail="Current model does not support item similarity"
            )

        try:
            # Get similar items
            if hasattr(self.model, 'get_similar_items'):
                similar = self.model.get_similar_items(item_id, n=n)
            else:
                similar = self.model.similar_items(item_id, n=n)

            # Format response
            similar_items = []
            for item_idx, score in similar:
                original_item_id = self.item_decoder.get(item_idx, item_idx)

                similar_items.append({
                    'item_id': original_item_id,
                    'item_idx': item_idx,
                    'similarity_score': float(score)
                })

            return similar_items

        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Similarity search failed: {str(e)}")


def create_app(model_path: Optional[str] = None) -> FastAPI:
    """
    Create and configure FastAPI application.

    Args:
        model_path: Path to saved model file

    Returns:
        Configured FastAPI app
    """
    app = FastAPI(
        title="Recommendation Engine API",
        description="Advanced recommendation system with multiple algorithms",
        version="1.0.0"
    )

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    # Initialize service
    service = RecommenderService(model_path)

    @app.get("/", response_model=Dict)
    async def root():
        """Root endpoint."""
        return {
            "message": "Recommendation Engine API",
            "version": "1.0.0",
            "endpoints": {
                "health": "/health",
                "recommend": "/recommend",
                "similar": "/similar"
            }
        }

    @app.get("/health", response_model=HealthResponse)
    async def health():
        """Health check endpoint."""
        return HealthResponse(
            status="healthy",
            model_loaded=service.model is not None,
            model_name=service.model_name
        )

    @app.post("/recommend", response_model=RecommendationResponse)
    async def recommend(request: RecommendationRequest):
        """
        Get personalized recommendations for a user.

        Args:
            request: Recommendation request

        Returns:
            Recommendation response with top-N items
        """
        recommendations = service.get_recommendations(
            user_id=request.user_id,
            n=request.n,
            exclude_interacted=request.exclude_interacted
        )

        return RecommendationResponse(
            user_id=request.user_id,
            recommendations=recommendations,
            model_name=service.model_name or "unknown"
        )

    @app.post("/similar", response_model=SimilarItemsResponse)
    async def similar_items(request: SimilarItemsRequest):
        """
        Get items similar to a given item.

        Args:
            request: Similar items request

        Returns:
            Similar items response
        """
        similar = service.get_similar_items(
            item_id=request.item_id,
            n=request.n
        )

        return SimilarItemsResponse(
            item_id=request.item_id,
            similar_items=similar,
            model_name=service.model_name or "unknown"
        )

    @app.post("/load_model")
    async def load_model(model_path: str):
        """
        Load a different model.

        Args:
            model_path: Path to model file

        Returns:
            Success message
        """
        try:
            service.load_model(model_path)
            return {"message": "Model loaded successfully", "model_name": service.model_name}
        except Exception as e:
            raise HTTPException(status_code=500, detail=f"Failed to load model: {str(e)}")

    return app


if __name__ == "__main__":
    import uvicorn

    # Create app
    app = create_app()

    # Run server
    uvicorn.run(app, host="0.0.0.0", port=8000)
