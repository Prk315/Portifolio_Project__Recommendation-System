"""
Run the recommendation API server.
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import uvicorn
from src.serving import create_app


def main():
    # Path to saved model
    model_path = Path('models/saved_models/als_model.pkl')

    if not model_path.exists():
        print("ERROR: Model not found!")
        print(f"Expected path: {model_path}")
        print("\nPlease train models first:")
        print("  python examples/train_models.py")
        return

    # Create app
    print(f"Loading model from: {model_path}")
    app = create_app(model_path=str(model_path))

    # Run server
    print("\nStarting API server...")
    print("API will be available at: http://localhost:8000")
    print("API docs at: http://localhost:8000/docs")
    print("\nPress Ctrl+C to stop")

    uvicorn.run(app, host="0.0.0.0", port=8000)


if __name__ == "__main__":
    main()
