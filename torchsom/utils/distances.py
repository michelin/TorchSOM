"""Utility functions for distances."""

import torch
import torch.nn.functional as F


def _euclidean_distance(
    data: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Compute Euclidean (L2) distance between input and weights.

    Args:
        data (torch.Tensor): [batch_size, num_features] tensor
        weights (torch.Tensor): [x, y, num_features] tensor

    Returns:
        torch.Tensor: tensor of Euclidean distances between input data and weights [batch_size, x, y]
    """
    batch_size = data.shape[0]
    x, y, n_features = weights.shape
    # Flatten weights for cdist: [x*y, n_features]
    weights_flat = weights.view(-1, n_features)
    # Calculate distances: [batch_size, x*y]
    distances = torch.cdist(data, weights_flat, p=2)
    return distances.view(batch_size, x, y)


def _cosine_distance(
    data: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Compute cosine distance between input and weights.

    Args:
        data (torch.Tensor): [batch_size, num_features] tensor
        weights (torch.Tensor): [x, y, num_features] tensor

    Returns:
        torch.Tensor: tensor of cosine distances between input data and weights [batch_size, x, y]
    """
    batch_size, n_features = data.shape
    x, y, _ = weights.shape
    # Flatten weights: [x*y, n_features]
    weights_flat = weights.view(-1, n_features)
    # Normalize data and weights: [batch_size, n_features] and [x*y, n_features]
    data_norm = F.normalize(data, dim=-1)
    weights_norm = F.normalize(weights_flat, dim=-1)
    # Cosine similarity: [batch_size, x*y]
    cos_sim = torch.mm(data_norm, weights_norm.T)
    # Convert to distance: [batch_size, x*y]
    cos_dist = torch.clamp(1 - cos_sim, 0.0, 1.0)
    return cos_dist.view(batch_size, x, y)


def _manhattan_distance(
    data: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Compute Manhattan (L1) distance between input and weights.

    Args:
        data (torch.Tensor): [batch_size, num_features] tensor
        weights (torch.Tensor): [x, y, num_features] tensor

    Returns:
        torch.Tensor: tensor of Manhattan distances between input data and weights [batch_size, x, y]
    """
    batch_size, n_features = data.shape
    x, y, _ = weights.shape
    # Flatten weights: [x*y, n_features]
    weights_flat = weights.view(-1, n_features)
    # Calculate distances: [batch_size, x*y]
    distances = torch.cdist(data, weights_flat, p=1)
    return distances.view(batch_size, x, y)


def _chebyshev_distance(
    data: torch.Tensor,
    weights: torch.Tensor,
) -> torch.Tensor:
    """Compute Chebyshev (L∞) distance between input and weights.

    Can't use cdist as p needs to be finite, so we use max reduction.

    Args:
        data (torch.Tensor): [batch_size, num_features] tensor
        weights (torch.Tensor): [x, y, num_features] tensor

    Returns:
        torch.Tensor: tensor of Chebyshev distances between input data and weights [batch_size, x, y]
    """
    batch_size, n_features = data.shape
    x, y, _ = weights.shape
    # Flatten weights: [x*y, n_features]
    weights_flat = weights.view(-1, n_features)
    # Pairwise absolute diffs: [batch_size, x*y, n_features]
    diffs = torch.abs(data.unsqueeze(1) - weights_flat.unsqueeze(0))
    # Max across features, resulting in L∞ distance: [batch_size, x*y]
    distances = diffs.max(dim=-1).values
    return distances.view(batch_size, x, y)


def _pairwise_euclidean_distance(
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
) -> torch.Tensor:
    """Compute pairwise Euclidean distance between two tensors.

    Args:
        tensor1 (torch.Tensor): [N, num_features] tensor
        tensor2 (torch.Tensor): [N, num_features] tensor

    Returns:
        torch.Tensor: [N] tensor of pairwise distances
    """
    return torch.norm(tensor1 - tensor2, p=2, dim=-1)


def _pairwise_cosine_distance(
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
) -> torch.Tensor:
    """Compute pairwise cosine distance between two tensors.

    Args:
        tensor1 (torch.Tensor): [N, num_features] tensor
        tensor2 (torch.Tensor): [N, num_features] tensor

    Returns:
        torch.Tensor: [N] tensor of pairwise distances
    """
    # Normalize tensors
    tensor1_norm = F.normalize(tensor1, dim=-1)
    tensor2_norm = F.normalize(tensor2, dim=-1)
    # Compute cosine similarity
    cos_sim = (tensor1_norm * tensor2_norm).sum(dim=-1)
    # Convert to distance
    return torch.clamp(1 - cos_sim, 0.0, 1.0)


def _pairwise_manhattan_distance(
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
) -> torch.Tensor:
    """Compute pairwise Manhattan distance between two tensors.

    Args:
        tensor1 (torch.Tensor): [N, num_features] tensor
        tensor2 (torch.Tensor): [N, num_features] tensor

    Returns:
        torch.Tensor: [N] tensor of pairwise distances
    """
    return torch.norm(tensor1 - tensor2, p=1, dim=-1)


def _pairwise_chebyshev_distance(
    tensor1: torch.Tensor,
    tensor2: torch.Tensor,
) -> torch.Tensor:
    """Compute pairwise Chebyshev distance between two tensors.

    Args:
        tensor1 (torch.Tensor): [N, num_features] tensor
        tensor2 (torch.Tensor): [N, num_features] tensor

    Returns:
        torch.Tensor: [N] tensor of pairwise distances
    """
    return torch.max(torch.abs(tensor1 - tensor2), dim=-1).values


DISTANCE_FUNCTIONS = {
    "euclidean": _euclidean_distance,
    "cosine": _cosine_distance,
    "manhattan": _manhattan_distance,
    "chebyshev": _chebyshev_distance,
}

PAIRWISE_DISTANCE_FUNCTIONS = {
    "euclidean": _pairwise_euclidean_distance,
    "cosine": _pairwise_cosine_distance,
    "manhattan": _pairwise_manhattan_distance,
    "chebyshev": _pairwise_chebyshev_distance,
}


class _FeatureScale:
    """Per-feature weights ("mask" in the SOM Toolbox), applied by rescaling features before an unweighted distance.

    ``euclidean`` uses sqrt(w), giving sum w_i (x_i - m_i)^2 under the root; ``manhattan`` and ``chebyshev`` use w.
    Zero-weight features are dropped rather than multiplied by 0, so NaN/inf in ignored columns cannot reach the distance.
    """

    def __init__(self, distance_function: str, feature_weights: torch.Tensor) -> None:
        """Initialize the scale.

        Args:
            distance_function (str): One of ``"euclidean"``, ``"manhattan"``, ``"chebyshev"``.
            feature_weights (torch.Tensor): Validated non-negative weights [num_features].

        Raises:
            ValueError: If ``distance_function`` has no weighted version (``cosine``).
        """
        if distance_function == "euclidean":
            scale = torch.sqrt(feature_weights)
        elif distance_function in ("manhattan", "chebyshev"):
            scale = feature_weights
        else:
            raise ValueError(
                f"feature_weights are not supported with distance_function='{distance_function}'"
            )
        self.distance_function = distance_function
        self.num_features = feature_weights.numel()
        self.active = torch.nonzero(scale > 0).flatten()
        self.scale = scale[self.active]

    def __call__(self, tensor: torch.Tensor) -> torch.Tensor:
        """Drop the zero-weight features of ``tensor`` (last dimension) and rescale the others.

        Args:
            tensor (torch.Tensor): Data [batch, num_features] or prototypes [..., num_features].

        Returns:
            torch.Tensor: Rescaled tensor with one feature per non-zero weight.

        Raises:
            ValueError: If the last dimension is not ``num_features`` (selecting columns would hide the mismatch).
        """
        if tensor.shape[-1] != self.num_features:
            raise ValueError(
                f"Expected {self.num_features} features (length of feature_weights), got {tensor.shape[-1]}"
            )
        dtype = torch.promote_types(tensor.dtype, self.scale.dtype)
        selected = tensor.index_select(-1, self.active.to(tensor.device)).to(dtype)
        return selected * self.scale.to(device=tensor.device, dtype=dtype)

    def distance(self, data: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
        """Weighted distance between data and prototypes.

        Args:
            data (torch.Tensor): Input data [batch, num_features].
            weights (torch.Tensor): Prototypes [x, y, num_features].

        Returns:
            torch.Tensor: Distances [batch, x, y].
        """
        return DISTANCE_FUNCTIONS[self.distance_function](self(data), self(weights))
