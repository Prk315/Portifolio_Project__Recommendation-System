from setuptools import setup, find_packages

setup(
    name="recommendation-engine",
    version="1.0.0",
    description="Recommendation engine with collaborative filtering and matrix factorization",
    author="Bastian Thomsen",
    packages=find_packages(where="src"),
    package_dir={"": "src"},
    python_requires=">=3.8",
    install_requires=[
        "numpy>=1.24.0",
        "pandas>=2.0.0",
        "scikit-learn>=1.3.0",
        "scipy>=1.10.0",
        "implicit>=0.7.0",
        "lightfm>=1.17",
        "surprise>=0.1",
        "torch>=2.0.0",
        "fastapi>=0.104.0",
        "uvicorn>=0.24.0",
    ],
)
