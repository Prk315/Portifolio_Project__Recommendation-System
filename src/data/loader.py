import os
import requests
import zipfile
from pathlib import Path
from typing import Tuple, Optional
import pandas as pd
from tqdm import tqdm


class MovieLensLoader:
    """
    Loader for MovieLens datasets.
    Supports multiple versions: 100k, 1M, 10M, 25M, and latest.
    """

    URLS = {
        '100k': 'https://files.grouplens.org/datasets/movielens/ml-100k.zip',
        '1m': 'https://files.grouplens.org/datasets/movielens/ml-1m.zip',
        '10m': 'https://files.grouplens.org/datasets/movielens/ml-10m.zip',
        '25m': 'https://files.grouplens.org/datasets/movielens/ml-25m.zip',
        'latest-small': 'https://files.grouplens.org/datasets/movielens/ml-latest-small.zip',
    }

    def __init__(self, data_dir: str = 'data/raw'):
        """
        Initialize the MovieLens data loader.

        Args:
            data_dir: Directory to store downloaded data
        """
        self.data_dir = Path(data_dir)
        self.data_dir.mkdir(parents=True, exist_ok=True)

    def download(self, version: str = 'latest-small', force: bool = False) -> Path:
        """
        Download MovieLens dataset.

        Args:
            version: Dataset version ('100k', '1m', '10m', '25m', 'latest-small')
            force: Force re-download even if file exists

        Returns:
            Path to the extracted dataset directory
        """
        if version not in self.URLS:
            raise ValueError(f"Version must be one of {list(self.URLS.keys())}")

        url = self.URLS[version]
        zip_filename = f"ml-{version}.zip"
        zip_path = self.data_dir / zip_filename

        # Determine extraction directory name
        if version == 'latest-small':
            extract_dir = self.data_dir / 'ml-latest-small'
        elif version == '100k':
            extract_dir = self.data_dir / 'ml-100k'
        elif version == '1m':
            extract_dir = self.data_dir / 'ml-1m'
        elif version == '10m':
            extract_dir = self.data_dir / 'ml-10M100K'
        else:
            extract_dir = self.data_dir / f'ml-{version}'

        # Check if already downloaded
        if extract_dir.exists() and not force:
            print(f"Dataset already exists at {extract_dir}")
            return extract_dir

        # Download
        print(f"Downloading MovieLens {version} from {url}...")
        response = requests.get(url, stream=True)
        response.raise_for_status()

        total_size = int(response.headers.get('content-length', 0))

        with open(zip_path, 'wb') as f:
            with tqdm(total=total_size, unit='B', unit_scale=True) as pbar:
                for chunk in response.iter_content(chunk_size=8192):
                    f.write(chunk)
                    pbar.update(len(chunk))

        print(f"Extracting to {self.data_dir}...")
        with zipfile.ZipFile(zip_path, 'r') as zip_ref:
            zip_ref.extractall(self.data_dir)

        # Clean up zip file
        zip_path.unlink()

        print(f"Dataset ready at {extract_dir}")
        return extract_dir

    def load_ratings(self, version: str = 'latest-small') -> pd.DataFrame:
        """
        Load ratings data.

        Args:
            version: Dataset version

        Returns:
            DataFrame with columns: userId, movieId, rating, timestamp
        """
        dataset_path = self.download(version)

        if version == '100k':
            # u.data format: user id | item id | rating | timestamp
            ratings_file = dataset_path / 'u.data'
            df = pd.read_csv(
                ratings_file,
                sep='\t',
                names=['userId', 'movieId', 'rating', 'timestamp'],
                engine='python'
            )
        elif version == '1m':
            # ratings.dat format: UserID::MovieID::Rating::Timestamp
            ratings_file = dataset_path / 'ratings.dat'
            df = pd.read_csv(
                ratings_file,
                sep='::',
                names=['userId', 'movieId', 'rating', 'timestamp'],
                engine='python'
            )
        else:
            # ratings.csv format: userId,movieId,rating,timestamp
            ratings_file = dataset_path / 'ratings.csv'
            df = pd.read_csv(ratings_file)

        return df

    def load_movies(self, version: str = 'latest-small') -> pd.DataFrame:
        """
        Load movies metadata.

        Args:
            version: Dataset version

        Returns:
            DataFrame with movie information
        """
        dataset_path = self.download(version)

        if version == '100k':
            movies_file = dataset_path / 'u.item'
            df = pd.read_csv(
                movies_file,
                sep='|',
                encoding='latin-1',
                names=['movieId', 'title', 'release_date', 'video_release_date',
                       'imdb_url', 'unknown', 'Action', 'Adventure', 'Animation',
                       'Children', 'Comedy', 'Crime', 'Documentary', 'Drama',
                       'Fantasy', 'Film-Noir', 'Horror', 'Musical', 'Mystery',
                       'Romance', 'Sci-Fi', 'Thriller', 'War', 'Western'],
                engine='python'
            )
        elif version == '1m':
            movies_file = dataset_path / 'movies.dat'
            df = pd.read_csv(
                movies_file,
                sep='::',
                encoding='latin-1',
                names=['movieId', 'title', 'genres'],
                engine='python'
            )
        else:
            movies_file = dataset_path / 'movies.csv'
            df = pd.read_csv(movies_file)

        return df

    def load_all(self, version: str = 'latest-small') -> Tuple[pd.DataFrame, pd.DataFrame]:
        """
        Load both ratings and movies data.

        Args:
            version: Dataset version

        Returns:
            Tuple of (ratings_df, movies_df)
        """
        ratings = self.load_ratings(version)
        movies = self.load_movies(version)
        return ratings, movies
