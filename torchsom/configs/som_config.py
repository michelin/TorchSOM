"""Configuration for SOM parameters using pydantic for validation."""

from typing import Annotated, Literal

import torch
from pydantic import BaseModel, Field, model_validator


class SOMConfig(BaseModel):
    """Configuration for SOM parameters using pydantic for validation."""

    # Map structure parameters
    x: int = Field(..., description="Number of rows in the map", gt=0)
    y: int = Field(..., description="Number of columns in the map", gt=0)
    topology: Literal["rectangular", "hexagonal"] = Field(
        "rectangular", description="Grid topology"
    )

    # Training parameters
    epochs: int = Field(10, description="Number of training epochs", ge=1)
    batch_size: int = Field(5, description="Batch size for training", ge=1)
    learning_rate: float = Field(0.5, description="Initial learning rate", gt=0)
    sigma: float = Field(1.0, description="Initial neighborhood radius", gt=0)

    # Function choices
    neighborhood_function: Literal["gaussian", "mexican_hat", "bubble", "triangle"] = (
        Field(
            "gaussian",
            description="Function to determine neuron neighborhood influence",
        )
    )
    distance_function: Literal["euclidean", "cosine", "manhattan", "chebyshev"] = Field(
        "euclidean", description="Function to compute distances"
    )
    lr_decay_function: Literal[
        "lr_inverse_decay_to_zero", "lr_linear_decay_to_zero", "asymptotic_decay"
    ] = Field("asymptotic_decay", description="Learning rate decay function")
    sigma_decay_function: Literal[
        "sig_inverse_decay_to_one", "sig_linear_decay_to_one", "asymptotic_decay"
    ] = Field("asymptotic_decay", description="Sigma decay function")
    initialization_mode: Literal["random", "pca"] = Field(
        "random", description="Weight initialization method"
    )

    # Boundary conditions
    pbc: bool = Field(
        False,
        description="Enable periodic boundary conditions (toroidal topology)",
    )

    # Search backend
    search_backend: Literal["auto", "torch", "faiss"] = Field(
        "auto",
        description="BMU search backend. 'auto' uses FAISS when available and the "
        "distance metric is compatible, otherwise falls back to PyTorch.",
    )

    # Per-feature weights (mask)
    feature_weights: list[Annotated[float, Field(ge=0, allow_inf_nan=False)]] | None = (
        Field(
            None,
            description="Non-negative per-feature weights used to find the BMU (SOM Toolbox 'mask'). "
            "None keeps the unweighted behaviour. Not supported with the cosine distance.",
        )
    )

    # Other parameters
    neighborhood_order: int = Field(
        1, description="Neighborhood order for distance calculations", ge=1
    )
    device: str = Field(
        default_factory=lambda: "cuda" if torch.cuda.is_available() else "cpu",
        description="Device for tensor computations",
    )
    random_seed: int = Field(42, description="Random seed for reproducibility")

    @model_validator(mode="after")
    def _check_feature_weights(self) -> "SOMConfig":
        """Reject all-zero feature_weights and feature_weights with the cosine distance."""
        if self.feature_weights is not None:
            if not any(w > 0 for w in self.feature_weights):
                raise ValueError(
                    "feature_weights must contain at least one positive weight"
                )
            if self.distance_function == "cosine":
                raise ValueError(
                    "feature_weights are not supported with distance_function='cosine'"
                )
        return self
