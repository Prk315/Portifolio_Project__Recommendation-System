import pickle
from pathlib import Path
from typing import Dict, Optional


class ModelSaver:
    """Utility for saving and loading trained models."""

    @staticmethod
    def save_model(
        model,
        save_path: str,
        model_name: str,
        metadata: Optional[Dict] = None,
        user_decoder: Optional[Dict] = None,
        item_decoder: Optional[Dict] = None
    ):
        """
        Save a trained model with metadata.

        Args:
            model: Trained recommendation model
            save_path: Path to save model
            model_name: Name of the model
            metadata: Additional metadata
            user_decoder: User ID decoder
            item_decoder: Item ID decoder
        """
        save_path = Path(save_path)
        save_path.parent.mkdir(parents=True, exist_ok=True)

        model_data = {
            'model': model,
            'model_name': model_name,
            'metadata': metadata or {},
            'user_decoder': user_decoder or {},
            'item_decoder': item_decoder or {}
        }

        with open(save_path, 'wb') as f:
            pickle.dump(model_data, f)

        print(f"Model saved to {save_path}")

    @staticmethod
    def load_model(load_path: str) -> Dict:
        """
        Load a saved model.

        Args:
            load_path: Path to model file

        Returns:
            Dictionary with model and metadata
        """
        load_path = Path(load_path)

        if not load_path.exists():
            raise FileNotFoundError(f"Model not found at {load_path}")

        with open(load_path, 'rb') as f:
            model_data = pickle.load(f)

        print(f"Model loaded from {load_path}")
        print(f"Model name: {model_data.get('model_name', 'unknown')}")

        return model_data
