import torch
import torch.nn as nn
import numpy as np
from typing import List, Tuple, Optional
from torch.utils.data import Dataset, DataLoader


class NCFDataset(Dataset):
    """Dataset for Neural Collaborative Filtering."""

    def __init__(self, users, items, ratings):
        self.users = torch.LongTensor(users)
        self.items = torch.LongTensor(items)
        self.ratings = torch.FloatTensor(ratings)

    def __len__(self):
        return len(self.users)

    def __getitem__(self, idx):
        return self.users[idx], self.items[idx], self.ratings[idx]


class NeuralCollaborativeFiltering(nn.Module):
    """
    Neural Collaborative Filtering (NCF) model.
    Combines matrix factorization with multi-layer perceptron.
    """

    def __init__(
        self,
        n_users: int,
        n_items: int,
        embedding_dim: int = 64,
        hidden_layers: List[int] = [128, 64, 32],
        dropout: float = 0.2
    ):
        """
        Initialize NCF model.

        Args:
            n_users: Number of users
            n_items: Number of items
            embedding_dim: Dimension of embedding vectors
            hidden_layers: List of hidden layer sizes
            dropout: Dropout rate
        """
        super(NeuralCollaborativeFiltering, self).__init__()

        self.n_users = n_users
        self.n_items = n_items
        self.embedding_dim = embedding_dim

        # Embeddings
        self.user_embedding = nn.Embedding(n_users, embedding_dim)
        self.item_embedding = nn.Embedding(n_items, embedding_dim)

        # MLP layers
        layers = []
        input_size = embedding_dim * 2

        for hidden_size in hidden_layers:
            layers.append(nn.Linear(input_size, hidden_size))
            layers.append(nn.ReLU())
            layers.append(nn.Dropout(dropout))
            input_size = hidden_size

        # Output layer
        layers.append(nn.Linear(input_size, 1))

        self.mlp = nn.Sequential(*layers)

        # Initialize weights
        self._init_weights()

    def _init_weights(self):
        """Initialize embedding and layer weights."""
        nn.init.normal_(self.user_embedding.weight, std=0.01)
        nn.init.normal_(self.item_embedding.weight, std=0.01)

        for layer in self.mlp:
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight)
                nn.init.zeros_(layer.bias)

    def forward(self, user_idx, item_idx):
        """
        Forward pass.

        Args:
            user_idx: User indices
            item_idx: Item indices

        Returns:
            Predicted ratings
        """
        user_emb = self.user_embedding(user_idx)
        item_emb = self.item_embedding(item_idx)

        # Concatenate embeddings
        x = torch.cat([user_emb, item_emb], dim=-1)

        # Pass through MLP
        output = self.mlp(x)

        return output.squeeze()

    def fit(
        self,
        train_data,
        val_data=None,
        epochs: int = 10,
        batch_size: int = 256,
        lr: float = 0.001,
        weight_decay: float = 1e-5,
        device: str = 'cpu'
    ):
        """
        Train the NCF model.

        Args:
            train_data: Training data (users, items, ratings)
            val_data: Validation data (optional)
            epochs: Number of training epochs
            batch_size: Batch size
            lr: Learning rate
            weight_decay: Weight decay for regularization
            device: Device to train on ('cpu' or 'cuda')
        """
        self.to(device)

        # Create datasets
        train_dataset = NCFDataset(*train_data)
        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)

        if val_data is not None:
            val_dataset = NCFDataset(*val_data)
            val_loader = DataLoader(val_dataset, batch_size=batch_size)

        # Optimizer and loss
        optimizer = torch.optim.Adam(self.parameters(), lr=lr, weight_decay=weight_decay)
        criterion = nn.MSELoss()

        # Training loop
        for epoch in range(epochs):
            self.train()
            train_loss = 0.0

            for users, items, ratings in train_loader:
                users = users.to(device)
                items = items.to(device)
                ratings = ratings.to(device)

                # Forward pass
                predictions = self(users, items)
                loss = criterion(predictions, ratings)

                # Backward pass
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

                train_loss += loss.item()

            train_loss /= len(train_loader)

            # Validation
            if val_data is not None:
                self.eval()
                val_loss = 0.0

                with torch.no_grad():
                    for users, items, ratings in val_loader:
                        users = users.to(device)
                        items = items.to(device)
                        ratings = ratings.to(device)

                        predictions = self(users, items)
                        loss = criterion(predictions, ratings)
                        val_loss += loss.item()

                val_loss /= len(val_loader)
                print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}, Val Loss: {val_loss:.4f}")
            else:
                print(f"Epoch {epoch + 1}/{epochs} - Train Loss: {train_loss:.4f}")

    def predict(self, user_idx: int, item_idx: int, device: str = 'cpu') -> float:
        """
        Predict rating for a user-item pair.

        Args:
            user_idx: User index
            item_idx: Item index
            device: Device to use

        Returns:
            Predicted rating
        """
        self.eval()
        self.to(device)

        with torch.no_grad():
            user = torch.LongTensor([user_idx]).to(device)
            item = torch.LongTensor([item_idx]).to(device)
            prediction = self(user, item)

        return prediction.item()

    def recommend(
        self,
        user_idx: int,
        n: int = 10,
        candidate_items: Optional[List[int]] = None,
        device: str = 'cpu'
    ) -> List[Tuple[int, float]]:
        """
        Generate top-N recommendations for a user.

        Args:
            user_idx: User index
            n: Number of recommendations
            candidate_items: List of candidate items (if None, use all items)
            device: Device to use

        Returns:
            List of (item_idx, score) tuples
        """
        self.eval()
        self.to(device)

        if candidate_items is None:
            candidate_items = list(range(self.n_items))

        with torch.no_grad():
            users = torch.LongTensor([user_idx] * len(candidate_items)).to(device)
            items = torch.LongTensor(candidate_items).to(device)
            scores = self(users, items).cpu().numpy()

        # Sort by score
        top_indices = np.argsort(scores)[-n:][::-1]
        recommendations = [
            (candidate_items[idx], float(scores[idx]))
            for idx in top_indices
        ]

        return recommendations

    def get_user_embedding(self, user_idx: int) -> np.ndarray:
        """Get embedding for a user."""
        with torch.no_grad():
            embedding = self.user_embedding(torch.LongTensor([user_idx]))
        return embedding.cpu().numpy()[0]

    def get_item_embedding(self, item_idx: int) -> np.ndarray:
        """Get embedding for an item."""
        with torch.no_grad():
            embedding = self.item_embedding(torch.LongTensor([item_idx]))
        return embedding.cpu().numpy()[0]
